from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
RUN_PY = ROOT / "src" / "run.py"

ARGS = [
    "with",
    "datasets=coco",
    "train_type=TG_HGB_E2E_WO_STRUCT_ALIGN",
    "full_finetune_clip=True",
    "train_stage=2",
    "use_prompt_pool=False",
    "use_granular_ball=True",
    "use_scale_attention=True",
    "use_final_fusion=True",
    "ball_global_lambda=0.0",
    "ball_entity_lambda=0.0",
    "coarse_entity_lambda=0.0",
    "child_entity_lambda=0.0",
    "ball_bg_lambda=0.0",
    "parent_child_lambda=0.0",
    "sibling_sep_lambda=0.0",
    "aux_lambda=0.0",
]


def main():
    cmd = [sys.executable, str(RUN_PY), *ARGS]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
