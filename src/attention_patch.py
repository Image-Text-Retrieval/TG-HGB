

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DecoupledScaleAttention(nn.Module):
    def __init__(
            self,
            dim=768,
            num_heads=12,
            bg_gate_init=0.1,
            num_coarse_anchors=6,
            topk_fission=3,
            children_per_parent=2,
            alpha_init=0.0,
    ):
        """
        Args:
            dim: CLIP ViT-B/32 hidden dim，通常为 768。
            num_heads: CLIP ViT-B/32 通常为 12。
            bg_gate_init: 背景球参与 attention 的初始强度，建议 0.05~0.2。
        """
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads."

        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.scale_mlp = nn.Sequential(
            nn.Linear(1, 256),
            nn.GELU(),
            nn.Linear(256, dim)
        )

        self.norm = nn.LayerNorm(dim)

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        self.num_coarse_anchors = num_coarse_anchors
        self.topk_fission = topk_fission
        self.children_per_parent = children_per_parent
        self.num_child_anchors = topk_fission * children_per_parent

        # coarse=0, child=1, bg=2
        self.type_embed = nn.Embedding(3, dim)
        nn.init.trunc_normal_(self.type_embed.weight, std=0.02)

        # relation bias: [query_type, key_type]
        # 初始为 0，不破坏旧版 attention；训练中自己学习类型关系
        self.relation_bias = nn.Parameter(torch.zeros(3, 3))

        # 仍然使用零初始化，训练第一步严格等价于 identity
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

        # 背景弱连接门控：sigmoid 后约等于 bg_gate_init
        bg_gate_init = min(max(bg_gate_init, 1e-4), 1.0 - 1e-4)
        self.bg_gate_logit = nn.Parameter(
            torch.tensor(math.log(bg_gate_init / (1.0 - bg_gate_init)))
        )

    def forward(self, x, scales, ball_type_ids=None):
        """
        Args:
            x: 粒球特征 [B, N, D]，最后一个 token 默认是 background ball。
            scales: 每个球的 semantic scale [B, N]，建议来自 granular_ball.py。

        Returns:
            x_new: 更新后的粒球特征 [B, N, D]
        """
        B, N, C = x.shape
        assert scales.shape[:2] == (B, N), f"Expected scales shape [B, {N}], got {scales.shape}"

        # 尺度归一化，避免不同图片的 scale 数值范围影响训练稳定性
        scales_norm = scales / (scales.max(dim=1, keepdim=True).values + 1e-6)

        scale_emb = self.scale_mlp(scales_norm.unsqueeze(-1))  # [B, N, C]
        x_norm = self.norm(x)

        if ball_type_ids is None:
            # 默认顺序：[coarse balls, child balls, bg]
            num_coarse = self.num_coarse_anchors
            num_child = x.size(1) - num_coarse - 1

            ball_type_ids = torch.cat([
                torch.zeros(num_coarse, dtype=torch.long, device=x.device),
                torch.ones(num_child, dtype=torch.long, device=x.device),
                torch.full((1,), 2, dtype=torch.long, device=x.device),
            ], dim=0)

        type_emb = self.type_embed(ball_type_ids).unsqueeze(0).to(x.dtype)  # [1, N, C]

        # Q/K 加尺度，V 不加尺度，保护 CLIP 语义空间
        x_qk = x_norm + scale_emb + type_emb

        q = self.q_proj(x_qk).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_qk).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x_norm).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        attn_logits = (q @ k.transpose(-2, -1)) * self.scale  # [B, H, N, N]

        # type relation bias
        rel_bias = self.relation_bias[ball_type_ids][:, ball_type_ids]  # [N, N]
        attn_logits = attn_logits + rel_bias.view(1, 1, N, N).to(attn_logits.dtype)

        # B/32 的 patch 较粗，背景上下文不能完全丢掉。
        # 这里让最后一个背景球弱参与 attention：不是切断，而是降权。
        if N > 1:
            bg_gate = torch.sigmoid(self.bg_gate_logit)
            log_bg_gate = torch.log(torch.clamp(bg_gate, min=1e-6))

            bg_mask = torch.zeros(1, 1, N, N, device=x.device, dtype=x.dtype)
            bg_mask[:, :, -1, :] = 1.0   # bg 作为 query 看其他球
            bg_mask[:, :, :, -1] = 1.0   # 其他球看 bg
            bg_mask[:, :, -1, -1] = 0.0  # bg 自己看自己不降权

            attn_logits = attn_logits + bg_mask * log_bg_gate

        attn = F.softmax(attn_logits, dim=-1)

        x_out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x_out = self.out_proj(x_out)

        x_new = x + self.alpha * x_out
        return x_new


if __name__ == "__main__":
    batch_size = 2
    dim = 768
    num_balls = 13  # 6 coarse + 6 child + 1 background

    fake_merged_tokens = torch.randn(batch_size, num_balls, dim)
    fake_scales = torch.rand(batch_size, num_balls)

    attn_module = DecoupledScaleAttention(dim=dim, num_heads=12, bg_gate_init=0.1)
    x_new = attn_module(fake_merged_tokens, fake_scales)

    print("=== B/32 尺度注意力模块测试通过 ===")
    print(f"输入特征维度: {fake_merged_tokens.shape}")
    print(f"输出特征维度: {x_new.shape}")

    diff = torch.abs(x_new - fake_merged_tokens).max().item()
    print(f"初始状态下最大差值，应接近 0: {diff}")
