# TG-HGB Ablation - MSCOCO

## Main Ablation

| ID | Method | Key Setting | I2T R@1 | I2T R@5 | I2T R@10 | T2I R@1 | T2I R@5 | T2I R@10 | RSUM | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| COCO-A0 | TG-HGB-E2E Full | Full model |  |  |  |  |  |  |  | Main result |
| COCO-A1 | w/o Scale Attention | `use_scale_attention=False` |  |  |  |  |  |  |  | Test whether `attention_patch.py` is useful |
| COCO-A2 | w/o Child Fission | Coarse balls + background only |  |  |  |  |  |  |  | Test hierarchical fission |
| COCO-A3 | w/o Background Alignment | `ball_bg_lambda=0` |  |  |  |  |  |  |  | Test background branch |
| COCO-A4 | w/o Structured Alignment | Disable ball global/entity/bg losses |  |  |  |  |  |  |  | Keep original retrieval loss |
| COCO-A5 | w/o Final Fusion | `use_final_fusion=False` |  |  |  |  |  |  |  | Test final image feature fusion |

## Training Strategy

| ID | Method | CLIP Backbone | Trainable Part | I2T R@1 | T2I R@1 | RSUM | Notes |
|---|---|---|---|---:|---:|---:|---|
| COCO-T0 | CLIP-B/32 FT | fine-tuned | Full CLIP |  |  |  | Baseline |
| COCO-T1 | APSE_IPIK | fine-tuned jointly | CLIP + prompts |  |  |  | Baseline |
| COCO-T2 | TG-HGB-FrozenCLIP | frozen original CLIP | TG-HGB only |  |  |  | Module-only value |
| COCO-T3 | TG-HGB-stage | FT then frozen | TG-HGB only |  |  |  | Two-stage strategy |
| COCO-T4 | TG-HGB-E2E | fine-tuned jointly | CLIP + TG-HGB |  |  |  | Fair main comparison |

## Run Notes

- Dataset: MSCOCO
- Main metric: RSUM
- Key metrics to discuss: I2T R@1, T2I R@1
- Recommended main comparison: APSE_IPIK vs TG-HGB-E2E
