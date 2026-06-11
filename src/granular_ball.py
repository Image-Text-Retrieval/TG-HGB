

import torch
import torch.nn as nn
import torch.nn.functional as F


class FissionGranularRouting(nn.Module):
    def __init__(
        self,
        dim=768,
        text_dim=768,
        num_coarse_anchors=6,
        topk_fission=3,
        children_per_parent=2,
        tau_init=1.0,
        scale_alpha=0.6,
        return_routing_info=True,
    ):
        """
        Args:
            dim: CLIP ViT-B/32 visual token dim，通常为 768。
            text_dim: 映射到视觉 token 空间后的文本维度，推荐与 dim 相同。
            num_coarse_anchors: 粗实体球数量，B/32 下建议 6 或 8。
            topk_fission: 只对复杂度最高的 top-k 个粗实体球做裂变。
            children_per_parent: 每个被选中的粗实体球裂成几个子球。
            tau_init: soft routing 温度系数。
            scale_alpha: semantic scale 中 coverage 与 purity 的融合比例。
            return_routing_info: 是否返回 membership 等调试/正则信息。
        """
        super().__init__()

        self.dim = dim
        self.text_dim = text_dim
        self.num_coarse_anchors = num_coarse_anchors
        self.topk_fission = topk_fission
        self.children_per_parent = children_per_parent
        self.return_routing_info = return_routing_info

        self.num_child_anchors = topk_fission * children_per_parent
        self.num_entity_balls = num_coarse_anchors + self.num_child_anchors
        self.total_balls = self.num_entity_balls + 1

        self.tau = tau_init
        self.scale_alpha = scale_alpha

        # B/32 patch 较粗，先使用温和的先验强度。
        self.gamma_entity = nn.Parameter(torch.tensor(2.0))
        self.gamma_child = nn.Parameter(torch.tensor(2.0))

        # Stage-1：coarse entity anchors + background anchor
        self.coarse_centers = nn.Parameter(torch.randn(1, num_coarse_anchors + 1, dim))
        nn.init.trunc_normal_(self.coarse_centers, std=0.02)

        # Stage-2：每个被选中的 parent coarse ball 周围生成 child centers
        self.child_offsets = nn.Parameter(torch.randn(1, topk_fission, children_per_parent, dim))
        nn.init.trunc_normal_(self.child_offsets, std=0.02)

        # ===== V3: child center uses parent + local summary + offset =====
        self.child_parent_proj = nn.Linear(dim, dim, bias=False)
        self.child_local_proj = nn.Linear(dim, dim, bias=False)

        # 初始化成近似旧版本：一开始仍主要等价于 parent + offset
        nn.init.eye_(self.child_parent_proj.weight)
        nn.init.zeros_(self.child_local_proj.weight)

        # ===== V3: tri-term split score weights =====
        # order: learned_split, scale, variance, entity_mismatch
        self.split_score_weights = nn.Parameter(torch.tensor([1.0, 1.0, 1.0, 1.0]))

        self.proj_q = nn.Linear(dim, dim)
        self.proj_k = nn.Linear(dim, dim)

        # 文本引导先验：视觉 patch + 四个文本视角
        # 这里假定文本已经被映射到视觉 token space。
        self.prior_net = nn.Sequential(
            nn.Linear(dim + text_dim * 4, 256),
            nn.GELU(),
        )
        self.entity_head = nn.Linear(256, 1)
        self.split_head = nn.Linear(256, 1)

    @staticmethod
    def _safe_log(x, eps=1e-6):
        return torch.log(torch.clamp(x, min=eps, max=1.0))

    def _aggregate(self, membership, x):
        """
        Args:
            membership: [B, L, K]
            x: [B, L, D]
        Returns:
            balls: [B, K, D]
            raw_scales: [B, K]
        """
        raw_scales = membership.sum(dim=1)
        weights = membership.transpose(1, 2) / (raw_scales.unsqueeze(-1) + 1e-6)
        balls = torch.matmul(weights, x)
        return balls, raw_scales

    def _semantic_scale(self, membership, x, balls, raw_scales):
        """
        B/32 下不只用 patch count 当尺度。
        semantic scale = coverage + purity。
        """
        B, L, D = x.shape
        coverage = raw_scales / float(L)

        x_norm = F.normalize(x, dim=-1)
        balls_norm = F.normalize(balls, dim=-1)
        cos = torch.matmul(x_norm, balls_norm.transpose(1, 2))
        purity = ((cos + 1.0) * 0.5 * membership).sum(dim=1) / (raw_scales + 1e-6)
        purity = torch.clamp(purity, min=0.0, max=1.0)

        return self.scale_alpha * coverage + (1.0 - self.scale_alpha) * purity

    def forward(self, x, z_t, z_t_g, z_t_b, z_t_e):
        """
        Args:
            x: CLIP ViT-B/32 patch tokens，[B, 49, D]。
            z_t/z_t_g/z_t_b/z_t_e: 已映射到 visual token space 的文本特征，[B, text_dim]。

        Returns:
            x_merged: [B, 13, D]，默认 6 coarse + 6 child + 1 bg。
            scales: [B, 13]。
            aux_loss: 负载均衡辅助损失。
            routing_info: 可选 dict，含 membership / topk_idx / patch_tokens 等。
        """
        B, L, D = x.shape
        assert D == self.dim, f"Expected visual dim={self.dim}, but got {D}."
        assert z_t.size(-1) == self.text_dim, (
            f"Expected routed text dim={self.text_dim}, but got {z_t.size(-1)}. "
            "Please project CLIP text features with text_to_ball before calling this module."
        )

        # ---------- 1. 文本引导 patch 先验 ----------
        t_super = torch.cat([z_t, z_t_g, z_t_b, z_t_e], dim=-1)       # [B, 4T]
        t_expand = t_super.unsqueeze(1).expand(-1, L, -1)             # [B, L, 4T]
        prior_feat = self.prior_net(torch.cat([x, t_expand], dim=-1)) # [B, L, 256]

        p_entity = torch.sigmoid(self.entity_head(prior_feat)).squeeze(-1)  # [B, L]
        p_split = torch.sigmoid(self.split_head(prior_feat)).squeeze(-1)    # [B, L]

        # ---------- 2. Stage-1：coarse entity balls + background ball ----------
        q = F.normalize(self.proj_q(x), dim=-1)
        coarse_keys = F.normalize(
            self.proj_k(self.coarse_centers).expand(B, -1, -1),
            dim=-1,
        )
        coarse_sim = torch.matmul(q, coarse_keys.transpose(1, 2))  # [B, L, Kc+1]

        safe_entity = torch.clamp(p_entity, min=1e-4, max=1.0 - 1e-4)
        log_prior_entity = self._safe_log(safe_entity).unsqueeze(-1)
        log_prior_bg = self._safe_log(1.0 - safe_entity).unsqueeze(-1)

        log_prior_entity_expand = log_prior_entity.expand(-1, -1, self.num_coarse_anchors)
        coarse_log_prior = torch.cat([log_prior_entity_expand, log_prior_bg], dim=-1)

        gamma_entity = F.softplus(self.gamma_entity)
        coarse_membership = F.softmax(
            coarse_sim / self.tau + gamma_entity * coarse_log_prior,
            dim=-1,
        )  # [B, L, Kc+1]

        coarse_balls, coarse_raw_scales = self._aggregate(coarse_membership, x)
        coarse_entity_balls = coarse_balls[:, :self.num_coarse_anchors, :]
        bg_ball = coarse_balls[:, -1:, :]

        coarse_entity_membership = coarse_membership[:, :, :self.num_coarse_anchors]
        coarse_entity_scales = coarse_raw_scales[:, :self.num_coarse_anchors]
        bg_membership = coarse_membership[:, :, -1:]
        bg_raw_scale = coarse_raw_scales[:, -1:]

        eps = 1e-6

        # 1) learned split score: 原来的 p_split 加权平均
        learned_split_score = (
                                      coarse_entity_membership * p_split.unsqueeze(-1)
                              ).sum(dim=1) / (coarse_entity_scales + eps)  # [B, Kc]

        # 2) scale term: 覆盖范围越大，越可能值得裂
        scale_term = coarse_entity_scales / (coarse_entity_scales.max(dim=1, keepdim=True).values + eps)

        # 3) variance term: parent 内部越混杂，越值得裂
        # x: [B, L, D], coarse_entity_balls: [B, Kc, D]
        diff = x.unsqueeze(2) - coarse_entity_balls.unsqueeze(1)  # [B, L, Kc, D]
        dist2 = diff.pow(2).mean(dim=-1)  # [B, L, Kc]
        variance_term = (
                                coarse_entity_membership * dist2
                        ).sum(dim=1) / (coarse_entity_scales + eps)  # [B, Kc]
        variance_term = variance_term / (variance_term.max(dim=1, keepdim=True).values + eps)

        # 4) entity mismatch term: 和 entity text 越不匹配，越值得继续细分
        coarse_norm = F.normalize(coarse_entity_balls, dim=-1)
        entity_norm = F.normalize(z_t_e, dim=-1).unsqueeze(1)  # [B, 1, D]
        entity_sim = torch.sum(coarse_norm * entity_norm, dim=-1)  # [B, Kc]
        mismatch_term = 1.0 - entity_sim  # sim 越低，mismatch 越高
        mismatch_term = mismatch_term / (mismatch_term.max(dim=1, keepdim=True).values + eps)

        # 归一化组合权重
        w = F.softmax(self.split_score_weights, dim=0)

        coarse_split_score = (
                w[0] * learned_split_score
                + w[1] * scale_term
                + w[2] * variance_term
                + w[3] * mismatch_term
        )

        topk = min(self.topk_fission, self.num_coarse_anchors)
        topk_idx = torch.topk(coarse_split_score, k=topk, dim=-1).indices  # [B, topk]

        # ---------- 3. Stage-2：parent-local fission ----------
        selected_parent_balls = torch.gather(
            coarse_entity_balls,
            dim=1,
            index=topk_idx.unsqueeze(-1).expand(-1, -1, D),
        )  # [B, topk, D]

        # parent local summary: 每个 coarse ball 覆盖 patch 的局部平均
        parent_patch_summary = (
                                       coarse_entity_membership.transpose(1, 2) @ x
                               ) / (coarse_entity_scales.unsqueeze(-1) + 1e-6)  # [B, Kc, D]

        selected_local_summary = torch.gather(
            parent_patch_summary,
            dim=1,
            index=topk_idx.unsqueeze(-1).expand(-1, -1, D),
        )  # [B, topk, D]

        child_offsets = self.child_offsets[:, :topk, :, :]  # [1, topk, C, D]

        child_base = (
                self.child_parent_proj(selected_parent_balls)
                + self.child_local_proj(selected_local_summary)
        )  # [B, topk, D]

        child_centers = child_base.unsqueeze(2) + child_offsets
        child_centers = child_centers.reshape(B, topk * self.children_per_parent, D)

        child_keys = F.normalize(self.proj_k(child_centers), dim=-1)
        child_sim = torch.matmul(q, child_keys.transpose(1, 2))  # [B, L, topk*C]
        child_logits = child_sim.view(B, L, topk, self.children_per_parent) / self.tau

        # 局部 softmax：只在每个 parent 的 children 内竞争。
        child_local = F.softmax(child_logits, dim=-1)  # [B, L, topk, C]

        selected_parent_membership = torch.gather(
            coarse_entity_membership,
            dim=2,
            index=topk_idx.unsqueeze(1).expand(-1, L, -1),
        )  # [B, L, topk]

        # 子球总质量继承 parent 的局部质量，并由 p_split 控制。
        # 这样 child 分支不会退化为第二套全图 softmax。
        gamma_child = F.softplus(self.gamma_child)
        split_gate = torch.clamp(p_split.unsqueeze(-1), min=1e-4, max=1.0)
        parent_mass = selected_parent_membership * torch.pow(split_gate, gamma_child)

        child_membership = (
            parent_mass.unsqueeze(-1) * child_local
        ).reshape(B, L, topk * self.children_per_parent)  # [B, L, topk*C]

        child_balls, child_raw_scales = self._aggregate(child_membership, x)

        # ---------- 4. 拼接输出 ----------
        # [coarse entity balls, child entity balls, background ball]
        x_merged = torch.cat([coarse_entity_balls, child_balls, bg_ball], dim=1)

        entity_membership_all = torch.cat([coarse_entity_membership, child_membership], dim=-1)
        entity_balls_all = torch.cat([coarse_entity_balls, child_balls], dim=1)
        entity_raw_scales_all = torch.cat([coarse_entity_scales, child_raw_scales], dim=1)

        entity_scales = self._semantic_scale(
            entity_membership_all, x, entity_balls_all, entity_raw_scales_all
        )
        bg_scale = self._semantic_scale(bg_membership, x, bg_ball, bg_raw_scale)
        scales = torch.cat([entity_scales, bg_scale], dim=1)

        # ---------- 5. 辅助损失 ----------
        coarse_prob_mean = coarse_entity_membership.mean(dim=(0, 1))
        aux_coarse = self.num_coarse_anchors * torch.sum(coarse_prob_mean * coarse_prob_mean)

        child_prob_mean = child_membership.mean(dim=(0, 1))
        aux_child = child_membership.shape[-1] * torch.sum(child_prob_mean * child_prob_mean)

        aux_loss = aux_coarse + 0.5 * aux_child

        if not self.return_routing_info:
            return x_merged, scales, aux_loss

        full_membership = torch.cat(
            [coarse_entity_membership, child_membership, bg_membership], dim=-1
        )

        # ball type ids: coarse=0, child=1, bg=2
        ball_type_ids = torch.cat([
            torch.zeros(self.num_coarse_anchors, dtype=torch.long, device=x.device),
            torch.ones(topk * self.children_per_parent, dtype=torch.long, device=x.device),
            torch.full((1,), 2, dtype=torch.long, device=x.device),
        ], dim=0)  # [total_balls]

        child_parent_index = topk_idx.unsqueeze(-1).expand(
            -1, topk, self.children_per_parent
        ).reshape(B, topk * self.children_per_parent)  # [B, num_child]

        routing_info = {
            "membership": full_membership,
            "coarse_membership": coarse_membership,
            "child_membership": child_membership,
            "patch_tokens": x,
            "topk_idx": topk_idx,
            "p_entity": p_entity,
            "p_split": p_split,
            "coarse_split_score": coarse_split_score,

            # V3 added
            "ball_type_ids": ball_type_ids,
            "child_parent_index": child_parent_index,
            "coarse_entity_balls": coarse_entity_balls,
            "child_balls": child_balls,
            "bg_ball": bg_ball,
        }
        return x_merged, scales, aux_loss, routing_info


if __name__ == "__main__":
    batch_size = 2
    dim = 768
    text_dim = 768

    fake_vision_patches = torch.randn(batch_size, 49, dim)
    fake_z_t = torch.randn(batch_size, text_dim)
    fake_z_t_g = torch.randn(batch_size, text_dim)
    fake_z_t_b = torch.randn(batch_size, text_dim)
    fake_z_t_e = torch.randn(batch_size, text_dim)

    routing = FissionGranularRouting(
        dim=dim,
        text_dim=text_dim,
        num_coarse_anchors=6,
        topk_fission=3,
        children_per_parent=2,
    )

    x_merged, scales, aux_loss, info = routing(
        fake_vision_patches, fake_z_t, fake_z_t_g, fake_z_t_b, fake_z_t_e
    )

    print("=== B/32 两阶段粒球模块测试通过 ===")
    print(f"输入 patch 维度: {fake_vision_patches.shape}")
    print(f"输出粒球维度: {x_merged.shape}  # 默认应为 [2, 13, 768]")
    print(f"尺度维度: {scales.shape}        # 默认应为 [2, 13]")
    print(f"membership 维度: {info['membership'].shape}  # 默认应为 [2, 49, 13]")
    print(f"辅助损失: {aux_loss.item():.4f}")
