# run.py
import os
import copy
import pytorch_lightning as pl
import torch

from config import ex
from modal import DoubleEncoder
from data import F30kDataModule, MscocoDataModule


def create_datamodule(_config, dataset_name):
    if "f30k" in dataset_name:
        return F30kDataModule(_config)
    elif "coco" in dataset_name:
        return MscocoDataModule(_config)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")


# 你的新默认配置
ex.add_config({
    "train_type": "TG_HGB_V1H",
    "clip_name": "ViT-B/32",

    "use_prompt_pool": False,
    "use_granular_ball": True,
    "use_scale_attention": True,
    "use_final_fusion": True,
    "eval_use_global_as_guide": True,

    "use_score_fusion": False,
    "use_score_fusion_loss": False,
    "score_lambda_g": 0.0,
    "score_lambda_e": 0.0,
    "score_lambda_b": 0.0,
    "eval_split": "test",
    "load_clip_backbone_only": True,

    "num_coarse_anchors": 6,
    "topk_fission": 3,
    "children_per_parent": 2,
    "gb_tau": 1.0,
    "gb_scale_alpha": 0.6,
    "num_heads_ball": 12,
    "bg_gate_init": 0.1,

    "train_stage": 1,
    "unfreeze_visual_blocks": 2,
    "unfreeze_text": False,
    "unfreeze_text_blocks": 1,

    "ball_lambda": 0.2,
    "aux_lambda": 0.01,
    "decouple_lambda": 0.0,
    "consistency_lambda": 0.0,
    "text_decouple_margin": 0.2,
    "ball_global_lambda": 0.15,
    "ball_entity_lambda": 0.0,
    "coarse_entity_lambda": 0.15,
    "child_entity_lambda": 0.10,
    "ball_bg_lambda": 0.03,
    "parent_child_lambda": 0.001,
    "sibling_sep_lambda": 0.0005,
    "sibling_sep_margin": 0.7,

    "score_loss_lambda": 0.0,
    "compact_lambda": 0.0,
    "bg_decouple_lambda": 0.0,
    "bg_decouple_margin": 0.2,

    "run_val_each_epoch": True,
    "val_eval_start_epoch": 0,
    "auto_test_after_train": False,
    "save_all_epoch_ckpt": True,

    "new_module_lr": 1e-5,
})


@ex.automain
def main(_config):
    print(_config)
    _config = copy.deepcopy(_config)

    pl.seed_everything(_config["seed"], workers=True)

    dataset_name = _config["datasets"]
    exp_name = f"finetune_irtr_{dataset_name}"
    _config["exp_name"] = exp_name

    fusion_tag = "fusion_gate" if _config.get("use_final_fusion", False) else "nofusion"

    if _config.get("use_prompt_pool", False):
        method_tag = "apse_prompt"
    elif _config.get("full_finetune_clip", False) and not _config.get("use_granular_ball", False):
        method_tag = "clip_full"
    elif _config.get("use_granular_ball", False):
        method_tag = "tg_hgb"
    else:
        method_tag = "clip_basic"

    cap_tag = "5cap" if _config.get("use_all_captions_train", False) else "1cap"

    score_tag = "score" if _config.get("use_score_fusion", False) else "noscore"

    loss_tag = "scoreloss" if _config.get("use_score_fusion_loss", False) else "noscoreloss"

    bgw = _config.get("ball_bg_lambda", _config.get("ball_lambda", 0.2))
    bgw_tag = "bglow" if bgw < _config.get("ball_lambda", 0.2) else "bgeq"
    train_type_tag = str(_config.get("train_type", "default")).replace("/", "-").replace(" ", "_")

    run_name = (
        f"{exp_name}_seed{_config['seed']}_"
        f"{_config['clip_name'].replace('/', '-')}_"
        f"{train_type_tag}_"
        f"{method_tag}_{cap_tag}_"
        f"stage{_config['train_stage']}_{fusion_tag}_{score_tag}_{loss_tag}_{bgw_tag}"
    )

    _config["run_name"] = run_name

    model = DoubleEncoder(_config)
    model.cuda()

    # =========================
    # Load checkpoint for test or training initialization
    # =========================
    ckpt_path = None
    load_clip_backbone_only = False

    if _config.get("test_only", False):
        # 测试时：加载完整模型
        ckpt_path = _config.get("checkpoint", None)
        load_clip_backbone_only = False
    else:
        # 训练初始化时：从 load_path 加载
        ckpt_path = _config.get("load_path", None)

        # 默认训练初始化只加载 CLIP 主干
        # 如果你以后想从粒球 stage1 继续训练 stage2，可以命令行设为 False
        load_clip_backbone_only = _config.get("load_clip_backbone_only", True)

    if ckpt_path is not None and ckpt_path != "" and ckpt_path != "PATH":
        print(f"[*] Loading checkpoint weights from: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu")

        state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

        if load_clip_backbone_only:
            print("[*] Loading CLIP backbone only.")

            state_dict = {
                k: v for k, v in state_dict.items()
                if k.startswith("model.") or k == "logit_scale"
            }
        else:
            print("[*] Loading full model checkpoint.")

        missing, unexpected = model.load_state_dict(state_dict, strict=False)

        print(f"[*] Missing keys: {len(missing)}")
        print(f"[*] Unexpected keys: {len(unexpected)}")

        if len(missing) > 0:
            print("[*] First missing keys:", missing[:10])
        if len(unexpected) > 0:
            print("[*] First unexpected keys:", unexpected[:10])

    os.makedirs(_config["log_dir"], exist_ok=True)

    ckpt_dir = os.path.join(_config["log_dir"], _config["run_name"], "checkpoints")

    if _config.get("run_val_each_epoch", True):
        checkpoint_callback = pl.callbacks.ModelCheckpoint(
            monitor="best_irtr",  # best_irtr 实际就是 val RSUM
            mode="max",
            save_top_k=-1 if _config.get("save_all_epoch_ckpt", True) else 1,
            save_last=True,
            dirpath=ckpt_dir,
            filename="e{epoch:02d}-valRSUM{best_irtr:.2f}",
            auto_insert_metric_name=False,
        )
    else:
        checkpoint_callback = pl.callbacks.ModelCheckpoint(
            save_top_k=-1,
            save_last=True,
            dirpath=ckpt_dir,
            filename="e{epoch:02d}",
            auto_insert_metric_name=False,
        )
    callbacks = [checkpoint_callback]

    print(f"当前数据集为: {dataset_name}")
    print(f"当前方法为: {_config['train_type']}")

    dm = create_datamodule(_config, dataset_name)
    model.set_current_dataset(dataset_name)

    logger = pl.loggers.TensorBoardLogger(
        _config["log_dir"],
        name=_config["run_name"],
    )

    trainer = pl.Trainer(
        gpus=_config["num_gpus"],
        distributed_backend="ddp" if _config["num_gpus"] > 1 else None,
        precision=_config["precision"],
        benchmark=True,
        deterministic=True,
        max_epochs=_config["max_epoch"],
        fast_dev_run=_config["fast_dev_run"],
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=10,
        flush_logs_every_n_steps=10,
        weights_summary="top",
        val_check_interval=_config["val_check_interval"],
        gradient_clip_algorithm="norm",
    )

    if not _config["test_only"]:
        trainer.fit(model, datamodule=dm)
        torch.save(
            model.state_dict(),
            os.path.join(_config["log_dir"], _config["run_name"], f"{dataset_name}_model.ckpt")
        )
    else:
        trainer.test(model, datamodule=dm, verbose=False)
