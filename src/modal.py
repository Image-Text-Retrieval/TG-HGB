import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import clip

from Prompt import Prompt
import objectives
import meter_utils

from granular_ball import FissionGranularRouting
from attention_patch import DecoupledScaleAttention


class DoubleEncoder(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.save_hyperparameters()

        self.devices = "cuda" if torch.cuda.is_available() else "cpu"

        # =========================
        # CLIP backbone
        # =========================
        clip_name = self.config.get("clip_name", "ViT-B/32")
        clip_model_path = self.config.get("clip_model_path", "")

        if clip_model_path:
            print(f"[*] Loading CLIP from local path: {clip_model_path}")
            self.model, self.preprocess = clip.load(
                name=clip_model_path,
                device=self.devices
            )
        else:
            print(f"[*] Loading CLIP by name: {clip_name}")
            self.model, self.preprocess = clip.load(
                name=clip_name,
                device=self.devices
            )

        # 保守起见，全部转 fp32，避免新模块混精度时不稳
        for module in self.model.modules():
            module.to(torch.float32)

        self.logit_scale = self.model.logit_scale
        self.visual_transformer = self.model.visual

        # CLIP visual hidden width
        self.visual_width = self.visual_transformer.conv1.weight.shape[0]

        # =========================
        # New visual modules
        # =========================
        self.ball_router = FissionGranularRouting(
            dim=self.visual_width,
            text_dim=self.visual_width,  # CLIP text 512 维先经 text_to_ball 映射到 visual token space
            num_coarse_anchors=self.config.get("num_coarse_anchors", 6),
            topk_fission=self.config.get("topk_fission", 3),
            children_per_parent=self.config.get("children_per_parent", 2),
            tau_init=self.config.get("gb_tau", 1.0),
            scale_alpha=self.config.get("gb_scale_alpha", 0.6),
        )

        self.scale_attn = DecoupledScaleAttention(
            dim=self.visual_width,
            num_heads=self.config.get("num_heads_ball", 12),
            bg_gate_init=self.config.get("bg_gate_init", 0.1),
            num_coarse_anchors=self.config.get("num_coarse_anchors", 6),
            topk_fission=self.config.get("topk_fission", 3),
            children_per_parent=self.config.get("children_per_parent", 2),
            alpha_init=self.config.get("scale_attn_alpha_init", 0.0),
        )

        self.text_embed_dim = self.model.text_projection.shape[1]   # CLIP 图文检索空间通常是 512 维

        # 将 CLIP 检索空间中的 512 维文本特征映射到视觉 token 空间，供 TG-HGB 路由使用
        self.text_to_ball = nn.Sequential(
            nn.Linear(self.text_embed_dim, self.visual_width),
            nn.LayerNorm(self.visual_width),
            nn.GELU(),
            nn.Linear(self.visual_width, self.visual_width),
        )

        # =========================
        # APSE / VPT prompt pool
        # =========================
        self.use_prompt_pool = self.config.get("use_prompt_pool", False)

        if self.use_prompt_pool:
            self.prompt = Prompt(
                length=self.config.get("prompt_length", 5),
                embed_dim=self.visual_width,
                embedding_key=self.config.get("embedding_key", "cls"),
                prompt_init=self.config.get("prompt_init", "uniform"),
                prompt_pool=self.config.get("prompt_pool", True),
                prompt_key=self.config.get("prompt_key", True),
                pool_size=self.config.get("pool_size", 10),
                top_k=self.config.get("top_k", 5),
                batchwise_prompt=self.config.get("batchwise_prompt", False),
                prompt_key_init=self.config.get("prompt_key_init", "uniform"),
            )
        else:
            self.prompt = None

        # =========================
        # Final retrieval fusion gate
        # =========================
        self.use_final_fusion = self.config.get("use_final_fusion", True)

        if self.use_final_fusion:
            # 零初始化：初始时 image_output_final == image_output_original
            # 不会一开始破坏 CLIP 原始检索空间
            self.final_fusion_gate = nn.Parameter(torch.zeros(1))

        # =========================
        # Entity coarse-child fusion gate
        # =========================
        # beta = sigmoid(entity_fuse_logit)
        # z_be = beta * z_bc + (1 - beta) * z_bch
        self.entity_fuse_logit = nn.Parameter(torch.zeros(1))

        # datasets name holder
        self.datasets = ['coco', 'f30k']
        self.current_dataset = None

        # apply freeze / unfreeze policy
        self._apply_freeze_policy()

    # =========================================================
    # Freeze policy
    # =========================================================
    def _freeze_module(self, module):
        for p in module.parameters():
            p.requires_grad = False

    def _unfreeze_module(self, module):
        for p in module.parameters():
            p.requires_grad = True

    def _apply_freeze_policy(self):
        """
        full_finetune_clip=True:
            训练整个 CLIP 主干，用于纯 CLIP strong baseline。

        train_stage=1:
            冻结 CLIP，只训练新模块。

        train_stage=2:
            解冻 CLIP 视觉尾部，可选解冻文本尾部。
        """

        stage = self.config.get("train_stage", 1)
        full_finetune_clip = self.config.get("full_finetune_clip", False)

        use_granular_ball = self.config.get("use_granular_ball", False)
        use_scale_attention = self.config.get("use_scale_attention", False)

        use_prompt_pool = self.config.get("use_prompt_pool", False)

        # 先全部冻结
        self._freeze_module(self.model)

        # 新模块默认也先冻结，避免纯 CLIP baseline 还训练粒球模块
        self._freeze_module(self.text_to_ball)
        self._freeze_module(self.ball_router)
        self._freeze_module(self.scale_attn)

        if hasattr(self, "prompt") and self.prompt is not None:
            self._freeze_module(self.prompt)

        if hasattr(self, "entity_fuse_logit"):
            self.entity_fuse_logit.requires_grad = False

        if hasattr(self, "final_fusion_gate"):
            self.final_fusion_gate.requires_grad = False

        # logit_scale 可以训练
        self.logit_scale.requires_grad = True

        # =====================================================
        # full_finetune_clip=True
        # 1) 纯 CLIP baseline: 只训练 CLIP。
        # 2) TG-HGB-E2E: 如果同时 use_granular_ball=True，也训练新模块。
        # =====================================================
        if full_finetune_clip:
            self._unfreeze_module(self.model)

            if use_prompt_pool and self.prompt is not None:
                self._unfreeze_module(self.prompt)

            if use_granular_ball:
                self._unfreeze_module(self.text_to_ball)
                self._unfreeze_module(self.ball_router)

                if hasattr(self, "entity_fuse_logit"):
                    self.entity_fuse_logit.requires_grad = True

                if hasattr(self, "final_fusion_gate"):
                    self.final_fusion_gate.requires_grad = True

            if use_scale_attention:
                self._unfreeze_module(self.scale_attn)


            return

        # =====================================================
        # 如果使用粒球/尺度注意力，才打开新模块
        # =====================================================
        if use_granular_ball:
            self._unfreeze_module(self.text_to_ball)
            self._unfreeze_module(self.ball_router)

            if hasattr(self, "entity_fuse_logit"):
                self.entity_fuse_logit.requires_grad = True

            if hasattr(self, "final_fusion_gate") and self.config.get("use_final_fusion", True):
                self.final_fusion_gate.requires_grad = True

        if use_scale_attention:
            self._unfreeze_module(self.scale_attn)

        if use_prompt_pool and self.prompt is not None:
            self._unfreeze_module(self.prompt)

        # stage 1：冻结 CLIP，只训练新模块
        if stage == 1:
            return

        # =====================================================
        # stage 2：轻微解冻 CLIP 视觉尾部
        # =====================================================
        unfreeze_visual_blocks = self.config.get("unfreeze_visual_blocks", 2)
        visual_blocks = self.model.visual.transformer.resblocks

        for blk in visual_blocks[-unfreeze_visual_blocks:]:
            self._unfreeze_module(blk)

        self._unfreeze_module(self.model.visual.ln_post)
        if hasattr(self.model.visual, "proj") and self.model.visual.proj is not None:
            self.model.visual.proj.requires_grad = True

        if self.config.get("unfreeze_text", False):
            unfreeze_text_blocks = self.config.get("unfreeze_text_blocks", 1)
            text_blocks = self.model.transformer.resblocks

            for blk in text_blocks[-unfreeze_text_blocks:]:
                self._unfreeze_module(blk)

            self._unfreeze_module(self.model.ln_final)
            if self.model.text_projection is not None:
                self.model.text_projection.requires_grad = True

    # =========================================================
    # Utilities
    # =========================================================
    def set_current_dataset(self, dataset_name):
        self.current_dataset = dataset_name

    def encode_text_with_grad(self, text_ids):
        return self.model.encode_text(text_ids)

    def extract_visual_tokens(self, images: torch.Tensor):
        """
        Returns:
            patch_tokens: [B, L, C]   (without CLS)
            cls_token:    [B, C]      (before projection)
            global_feat:  [B, D]      (projected CLIP retrieval feature)
        """
        v = self.model.visual

        x = v.conv1(images)                           # [B, C, H', W']
        x = x.reshape(x.shape[0], x.shape[1], -1)    # [B, C, L]
        x = x.permute(0, 2, 1)                       # [B, L, C]

        cls = v.class_embedding.to(x.dtype) + torch.zeros(
            x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
        )
        x = torch.cat([cls, x], dim=1)               # [B, 1+L, C]

        x = x + v.positional_embedding.to(x.dtype)
        x = v.ln_pre(x)

        x = x.permute(1, 0, 2)                       # NLD -> LND
        x = v.transformer(x)
        x = x.permute(1, 0, 2)                       # LND -> NLD

        cls_token = v.ln_post(x[:, 0, :])            # [B, C]
        patch_tokens = x[:, 1:, :]                   # [B, L, C]
        global_feat = cls_token @ v.proj             # [B, D]

        return patch_tokens, cls_token, global_feat

    def encode_image_with_prompts(self, images: torch.Tensor, image_prompt: torch.Tensor):
        """
        APSE / VPT image encoder.

        images:       [B, 3, H, W]
        image_prompt: [B, P, C], C=768 for ViT-B/32

        return:
            prompt-enhanced image feature, [B, 512]
        """
        v = self.model.visual

        x = v.conv1(images)  # [B, C, H', W']
        x = x.reshape(x.shape[0], x.shape[1], -1)  # [B, C, L]
        x = x.permute(0, 2, 1)  # [B, L, C]

        cls = v.class_embedding.to(x.dtype).to(x.device) + torch.zeros(
            x.shape[0], 1, x.shape[-1],
            dtype=x.dtype,
            device=x.device,
        )

        x = torch.cat([cls, x], dim=1)  # [B, 1+L, C]
        x = x + v.positional_embedding.to(x.dtype)

        # APSE/VPT: prompt 插在 CLS 和 patch tokens 之间
        x = torch.cat(
            [
                x[:, :1, :],
                image_prompt.to(dtype=x.dtype, device=x.device),
                x[:, 1:, :],
            ],
            dim=1,
        )

        x = v.ln_pre(x)

        x = x.permute(1, 0, 2)  # NLD -> LND
        x = v.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD

        x = v.ln_post(x[:, 0, :])

        if v.proj is not None:
            x = x @ v.proj

        return x

    # =========================================================
    # Main inference
    # =========================================================
    def infer1(self, batch, image_token_type_idx=1, img=None):
        if img is None:
            if f"image_{image_token_type_idx - 1}" in batch:
                imgkey = f"image_{image_token_type_idx - 1}"
            else:
                imgkey = "image"
            img = batch[imgkey].cuda()

        original_text_ids = batch["original_text_ids"].cuda()

        has_struct_text = (
                "global_text_ids" in batch
                and "background_text_ids" in batch
                and "entity_text_ids" in batch
        )

        if has_struct_text:
            global_text_ids = batch["global_text_ids"].cuda()
            background_text_ids = batch["background_text_ids"].cuda()
            entity_text_ids = batch["entity_text_ids"].cuda()
        else:
            global_text_ids = None
            background_text_ids = None
            entity_text_ids = None

        # =========================
        # Text branch
        # =========================
        text_output_original = self.encode_text_with_grad(original_text_ids)
        text_output_original = text_output_original / text_output_original.norm(dim=1, keepdim=True)

        if has_struct_text:
            text_output_global = self.encode_text_with_grad(global_text_ids)
            text_output_background = self.encode_text_with_grad(background_text_ids)
            text_output_entity = self.encode_text_with_grad(entity_text_ids)

            text_output_global = text_output_global / text_output_global.norm(dim=1, keepdim=True)
            text_output_background = text_output_background / text_output_background.norm(dim=1, keepdim=True)
            text_output_entity = text_output_entity / text_output_entity.norm(dim=1, keepdim=True)
        else:
            text_output_global = None
            text_output_background = None
            text_output_entity = None

        # =========================
        # Global image branch
        # =========================
        patch_tokens, cls_token, global_feat = self.extract_visual_tokens(img)
        image_output_original = global_feat / global_feat.norm(dim=1, keepdim=True)

        ret = {
            "text_output_original": text_output_original,
            "image_output_original": image_output_original,
        }

        # =========================
        # APSE / VPT prompt pool branch
        # =========================
        if self.config.get("use_prompt_pool", False) and not self.config.get("use_granular_ball", False):
            if self.prompt is None:
                raise RuntimeError("use_prompt_pool=True but self.prompt is None.")

            # 和旧 modal_prompts.py 保持一致：
            # 用视觉 token 和 CLS 特征选择 prompt
            prompt_query_tokens = torch.cat(
                [cls_token.unsqueeze(1), patch_tokens],
                dim=1,
            )

            prompt_out = self.prompt(
                x_embed=prompt_query_tokens,
                prompt_mask=None,
                cls_features=cls_token,
            )

            image_prompt = prompt_out["batched_prompt"]

            image_output_prompt = self.encode_image_with_prompts(img, image_prompt)
            image_output_prompt = F.normalize(image_output_prompt, dim=-1)

            # 关键：把 prompt 后的图像特征作为 image_output_original
            # 这样 compute_irtr_basic 不用改
            ret.update({
                "image_output_original": image_output_prompt,
                "image_output_prompt": image_output_prompt,

                # APSE-IPIK multi-perspective text features
                # 训练时用于 APSE 多视角文本 loss；验证/测试仍主要用 original_text 做检索
                "text_output_global": text_output_global,
                "text_output_background": text_output_background,
                "text_output_entity": text_output_entity,

                "prompt_idx": prompt_out.get("prompt_idx", None),
                "prompt_similarity": prompt_out.get("similarity", None),
            })

            return ret

        # ===== 把 CLIP 文本检索空间映射到粒球空间 =====
        if has_struct_text and self.config.get("use_granular_ball", True):
            text_ball_original = F.normalize(self.text_to_ball(text_output_original), dim=-1)
            text_ball_global = F.normalize(self.text_to_ball(text_output_global), dim=-1)
            text_ball_background = F.normalize(self.text_to_ball(text_output_background), dim=-1)
            text_ball_entity = F.normalize(self.text_to_ball(text_output_entity), dim=-1)

            # 训练阶段可以用 original caption 引导；验证/测试阶段默认改用 image-level Global 描述，
            # 避免 query caption 直接参与图像表示。
            if (not self.training) and self.config.get("eval_use_global_as_guide", True):
                text_ball_original_for_router = text_ball_global
            else:
                text_ball_original_for_router = text_ball_original

            router_out = self.ball_router(
                patch_tokens,
                text_ball_original_for_router,
                text_ball_global,
                text_ball_background,
                text_ball_entity,
            )

            if len(router_out) == 4:
                raw_balls, scales, aux_loss, routing_info = router_out
            else:
                raw_balls, scales, aux_loss = router_out
                routing_info = {}

            balls = raw_balls

            if self.config.get("use_scale_attention", True):
                balls = self.scale_attn(
                    balls,
                    scales,
                    routing_info.get("ball_type_ids", None),
                )

            # =========================
            # Structured Ball Alignment Head
            # =========================
            num_coarse = self.config.get("num_coarse_anchors", 6)
            topk = self.config.get("topk_fission", 3)
            children_per_parent = self.config.get("children_per_parent", 2)
            num_child = topk * children_per_parent

            # balls layout:
            # [coarse entity balls, child entity balls, background ball]
            coarse_balls = balls[:, :num_coarse, :]
            child_balls = balls[:, num_coarse:num_coarse + num_child, :]
            bg_ball = balls[:, -1, :]

            coarse_scales = scales[:, :num_coarse]
            child_scales = scales[:, num_coarse:num_coarse + num_child]

            # 1) coarse entity representation
            coarse_w = torch.softmax(coarse_scales, dim=-1).unsqueeze(-1)
            z_bc_raw = torch.sum(coarse_w * coarse_balls, dim=1)

            # 2) child entity representation
            child_w = torch.softmax(child_scales, dim=-1).unsqueeze(-1)
            z_bch_raw = torch.sum(child_w * child_balls, dim=1)

            # 3) background representation
            z_bb_raw = bg_ball

            # 4) ball-level global representation
            # 注意：z_bglo 不是 global ball，而是 all balls pooled representation
            all_w = torch.softmax(scales, dim=-1).unsqueeze(-1)
            z_bglo_raw = torch.sum(all_w * balls, dim=1)

            # project visual-token space -> CLIP retrieval space
            proj = self.model.visual.proj

            z_bc = z_bc_raw @ proj
            z_bch = z_bch_raw @ proj
            z_bb = z_bb_raw @ proj
            z_bglo = z_bglo_raw @ proj

            z_bc = F.normalize(z_bc, dim=-1)
            z_bch = F.normalize(z_bch, dim=-1)
            z_bb = F.normalize(z_bb, dim=-1)
            z_bglo = F.normalize(z_bglo, dim=-1)

            # 5) learnable coarse-child entity fusion
            beta = torch.sigmoid(self.entity_fuse_logit).to(dtype=z_bc.dtype, device=z_bc.device)

            z_be = beta * z_bc + (1.0 - beta) * z_bch
            z_be = F.normalize(z_be, dim=-1)


            if self.config.get("use_final_fusion", True):
                train_fusion_alpha = self.config.get("train_fusion_alpha", None)
                eval_fusion_alpha = self.config.get("eval_fusion_alpha", None)

                if self.training and train_fusion_alpha is not None:
                    gate = torch.tensor(
                        float(train_fusion_alpha),
                        device=image_output_original.device,
                        dtype=image_output_original.dtype,
                    )
                elif (not self.training) and eval_fusion_alpha is not None:
                    gate = torch.tensor(
                        float(eval_fusion_alpha),
                        device=image_output_original.device,
                        dtype=image_output_original.dtype,
                    )
                else:
                    gate = torch.tanh(self.final_fusion_gate)

                image_output_final = F.normalize(
                    image_output_original + gate * z_bglo,
                    dim=-1
                )
            else:
                gate = torch.zeros(
                    1,
                    device=image_output_original.device,
                    dtype=image_output_original.dtype,
                )
                image_output_final = image_output_original

            ret.update({
                "image_output_ball_global": z_bglo,
                "image_output_ball_entity": z_be,
                "image_output_ball_bg": z_bb,
                "image_output_ball_coarse": z_bc,
                "image_output_ball_child": z_bch,

                "image_output_final": image_output_final,
                "final_fusion_gate": gate,
                "entity_fuse_beta": float(torch.sigmoid(self.entity_fuse_logit).detach().cpu()) if hasattr(self,"entity_fuse_logit") else 0.0,

                "ball_aux_loss": aux_loss,
                "ball_scales": scales,

                # raw_ball_tokens: scale attention 前；attended_ball_tokens: scale attention 后。
                "raw_ball_tokens": raw_balls,
                "attended_ball_tokens": balls,
                "ball_membership": routing_info.get("membership", None),
                "patch_tokens_for_ball": routing_info.get("patch_tokens", None),
                "topk_idx": routing_info.get("topk_idx", None),
                "p_entity": routing_info.get("p_entity", None),
                "p_split": routing_info.get("p_split", None),
                "coarse_split_score": routing_info.get("coarse_split_score", None),

                # V3 loss / type-aware attention 需要
                "ball_type_ids": routing_info.get("ball_type_ids", None),
                "child_balls_for_loss": routing_info.get("child_balls", None),
                "child_membership_for_loss": routing_info.get("child_membership", None),
                "coarse_entity_balls_for_loss": routing_info.get("coarse_entity_balls", None),

                "text_output_global": text_output_global,
                "text_output_background": text_output_background,
                "text_output_entity": text_output_entity,

            })

        return ret


    # =========================================================
    # Lightning hooks
    # =========================================================

    def forward(self, batch):
        ret = dict()

        if "irtr" in self.current_tasks:
            use_prompt_pool = self.config.get("use_prompt_pool", False)
            use_granular_ball = self.config.get("use_granular_ball", False)
            use_decoupled_text = self.config.get("use_decoupled_text", False)

            # 完整 APSE-IPIK:
            # prompt pool + original/global/background/entity 多视角文本
            if use_prompt_pool and use_decoupled_text and not use_granular_ball:
                ret.update(objectives.compute_irtr_apse(self, batch))

            # TG-HGB:
            # granular ball + G/B/E 结构化球级对齐
            elif use_granular_ball and use_decoupled_text:
                ret.update(objectives.compute_irtr_ball(self, batch))

            # CLIP 或 prompt-only:
            # 只用 original caption
            else:
                ret.update(objectives.compute_irtr_basic(self, batch))

        return ret

    def training_step(self, batch, batch_idx):
        import os
        import csv

        meter_utils.set_task(self)
        output = self(batch)

        total_loss = output["irtr_loss"]

        # 记录到 TensorBoard / logger
        self.log("total_loss", total_loss, prog_bar=True, on_step=True, on_epoch=True)
        for k, v in output.items():
            if "loss" in k:
                self.log(k, v, prog_bar=False, on_step=True, on_epoch=True)

        # 额外写入 CSV 文件，避免终端打印过多
        log_every = self.config.get("loss_csv_interval", 10)
        if batch_idx % log_every == 0:
            save_dir = os.path.join(
                self.config.get("log_dir", "."),
                self.config.get("run_name", self.config.get("exp_name", "default_exp"))
            )
            os.makedirs(save_dir, exist_ok=True)
            csv_path = os.path.join(save_dir, "train_loss_log.csv")

            def _loss_value(name):
                value = output.get(name, None)
                if value is None:
                    return 0.0
                if torch.is_tensor(value):
                    return float(value.detach().cpu())
                return float(value)

            row = {
                "epoch": self.current_epoch,
                "step": int(batch_idx),
                "total_loss": _loss_value("irtr_loss"),
                "loss_final": _loss_value("loss_final"),
                "loss_score": _loss_value("loss_score"),
                "loss_global": _loss_value("loss_global"),
                "loss_ball_global": _loss_value("loss_ball_global"),
                "loss_ball_entity": _loss_value("loss_ball_entity"),
                "loss_coarse_entity": _loss_value("loss_coarse_entity"),
                "loss_child_entity": _loss_value("loss_child_entity"),
                "loss_ball_bg": _loss_value("loss_ball_bg"),
                "loss_parent_child": _loss_value("loss_parent_child"),
                "loss_sibling_sep": _loss_value("loss_sibling_sep"),
                "loss_compact": _loss_value("loss_compact"),
                "loss_child_local_compact": _loss_value("loss_child_local_compact"),
                "loss_bg_decouple": _loss_value("loss_bg_decouple"),
                "loss_text_decouple": _loss_value("loss_text_decouple"),
                "loss_text_consistency": _loss_value("loss_text_consistency"),
                "loss_ball_aux": _loss_value("loss_ball_aux"),
                "final_fusion_gate": float(torch.tanh(self.final_fusion_gate).detach().cpu()) if hasattr(self, "final_fusion_gate") else 0.0,

                "loss_apse_clip": _loss_value("loss_apse_clip"),
                "loss_apse_triplet": _loss_value("loss_apse_triplet"),
                "loss_apse_global": _loss_value("loss_apse_global"),
                "loss_apse_background": _loss_value("loss_apse_background"),
                "loss_apse_entity": _loss_value("loss_apse_entity"),
            }

            file_exists = os.path.isfile(csv_path)
            with open(csv_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                if not file_exists:
                    writer.writeheader()
                writer.writerow(row)

        return total_loss

    def training_epoch_end(self, outs):
        pass

    def validation_step(self, batch, batch_idx):
        pass

    def validation_epoch_end(self, outs):
        # fast_dev_run 只用于检查代码是否跑通，不跑完整 val 检索
        if getattr(self.trainer, "fast_dev_run", False):
            return

        # 跳过 Lightning 训练前的 sanity validation
        if getattr(self.trainer, "sanity_checking", False):
            return

        if not self.config.get("run_val_each_epoch", True):
            return

        start_epoch = self.config.get("val_eval_start_epoch", 0)
        if self.current_epoch < start_epoch:
            return

        # 每个 epoch 后在 val split 上做标准检索评估
        meter_utils.epoch_eval_irtr(self)

    def test_step(self, batch, batch_idx):
        pass

    def test_epoch_end(self, outs):
        meter_utils.epoch_eval_irtr(self, is_test=True)

    def configure_optimizers(self):
        base_lr = self.hparams.config["learning_rate"]
        new_lr = self.hparams.config.get("new_module_lr", base_lr * 10)

        new_params = []
        backbone_params = []

        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if (
                    "ball_router" in name
                    or "scale_attn" in name
                    or "text_to_ball" in name
                    or "final_fusion_gate" in name
                    or "entity_fuse" in name
                    or "prompt" in name
            ):
                new_params.append(p)
            else:
                backbone_params.append(p)

        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": base_lr},
                {"params": new_params, "lr": new_lr},
            ],
            weight_decay=self.hparams.config["weight_decay"],
            betas=(0.9, 0.99),
        )

        # =========================
        # Debug optimizer groups
        # =========================
        print("=" * 80)
        print("[OPTIM] Parameter groups check")
        print(f"[OPTIM] base_lr={base_lr}, new_module_lr={new_lr}")

        n_backbone = sum(p.numel() for p in backbone_params if p.requires_grad)
        n_new = sum(p.numel() for p in new_params if p.requires_grad)

        print(f"[OPTIM] backbone_params: {n_backbone}")
        print(f"[OPTIM] new_module_params: {n_new}")

        for i, group in enumerate(optimizer.param_groups):
            n_params = sum(p.numel() for p in group["params"] if p.requires_grad)
            print(
                f"[OPTIM] group {i}: "
                f"lr={group['lr']}, "
                f"weight_decay={group.get('weight_decay', None)}, "
                f"params={n_params}"
            )
        print("=" * 80)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.hparams.config["max_epoch"],

            eta_min=1e-9
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }