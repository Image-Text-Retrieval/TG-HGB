# config.py
from sacred import Experiment

ex = Experiment("DOUBLEencoder")
ex_test = Experiment("Test")


def _loss_names(d):
    ret = {
        "itm": 0,
        "mlm": 0,
        "mpp": 0,
        "vqa": 0,
        "vcr": 0,
        "vcr_qar": 0,
        "nlvr2": 0,
        "irtr": 0,
        "contras": 0,
        "snli": 0,
    }
    ret.update(d)
    return ret


@ex.config
def config():
    exp_name = "finetune_irtr"
    seed = 0
    datasets = "f30k"
    loss_names = _loss_names({"irtr": 1})
    batch_size = 64
    margin = 0.1
    task_ids = None

    # =========================
    # Image / Backbone
    # =========================
    image_size = 224
    patch_size = 32
    image_only = False

    # 图像归一化方式
    # True: ImageNet/APSE normalization
    # False: OpenAI CLIP official normalization
    use_apse_transform = True

    # CLIP ViT-B/32 backbone
    clip_name = "ViT-B/32"
    clip_model_path = "D:/PyCharms/ViT-B-32.pt"

    # =========================
    # Text
    # =========================
    max_text_len = 77
    tokenizer = "clip"
    vocab_size = 30522
    whole_word_masking = False
    mlm_prob = 0.15

    # =========================
    # Pre-generated multi-perspective image descriptions
    # =========================
    use_decoupled_text = True
    strict_decoupled = True
    f30k_decoupled_jsonl = "D:/PyCharms/datasets/f30k/f30k_qwen_decoupled.jsonl"
    coco_decoupled_jsonl = "D:/PyCharms/datasets/coco/coco_qwen_decoupled.jsonl"
    use_all_captions_train = False

    # =========================
    # Training mode
    # =========================
    train_type = "TG_HGB_APSE"   # 文本引导层级粒球替换图像端 prompt pool
    use_granular_ball = True
    use_scale_attention = True
    full_finetune_clip = False
    load_clip_backbone_only = True

    # =========================
    # APSE / VPT Prompt Pool
    # =========================
    use_prompt_pool = False

    prompt_length = 5
    embedding_key = "cls"
    prompt_init = "uniform"
    prompt_pool = True
    prompt_key = True
    pool_size = 10
    top_k = 5
    batchwise_prompt = False
    prompt_key_init = "uniform"

    # =========================
    # APSE-IPIK loss
    # =========================
    apse_clip_lambda = 1.0
    apse_triplet_lambda = 1.0
    apse_triplet_margin = 0.2

    # =========================
    # APSE-IPIK text augmentation
    # =========================
    use_apse_ipik_text = False

    # =========================
    # TG-HGB two-stage granular ball / scale attention
    # =========================
    num_coarse_anchors = 6
    topk_fission = 3
    children_per_parent = 2
    gb_tau = 1.0
    gb_scale_alpha = 0.6
    num_heads_ball = 12

    # =========================
    # Freeze / unfreeze policy
    # =========================
    train_stage = 1                 # 1: 冻结CLIP，只训新模块；2: 部分解冻
    unfreeze_visual_blocks = 2
    unfreeze_text = False
    unfreeze_text_blocks = 1

    # =========================
    # Loss weights
    # =========================
    ball_lambda = 0.2
    aux_lambda = 0.01
    decouple_lambda = 0.0
    consistency_lambda = 0.0
    text_decouple_margin = 0.2

    # =========================
    # Branch-specific ball losses
    # =========================
    ball_global_lambda = 0.15
    ball_entity_lambda = 0.0  # 旧聚合 entity loss 只记录，不作为主监督
    ball_bg_lambda = 0.03
    coarse_entity_lambda = 0.15
    child_entity_lambda = 0.10
    parent_child_lambda = 0.001
    sibling_sep_lambda = 0.0005
    sibling_sep_margin = 0.7

    # =========================
    # Second-stage structure losses
    # =========================
    score_loss_lambda = 0.0
    compact_lambda = 0.0
    local_child_compact_lambda = 0.0
    bg_decouple_lambda = 0.0
    bg_decouple_margin = 0.2

    # =========================
    # Final feature fusion
    # =========================
    use_final_fusion = True
    train_fusion_alpha = None
    eval_fusion_alpha = None
    eval_use_global_as_guide = True

    # =========================
    # Multi-branch score fusion
    # =========================
    use_score_fusion = False  # eval/test 阶段是否使用 score fusion
    use_score_fusion_loss = False  # train 阶段是否用 score fusion loss

    score_lambda_g = 0.02
    score_lambda_e = 0.0  # V2 默认关闭旧的 entity aggregate
    score_lambda_c = 0.05
    score_lambda_ch = 0.05
    score_lambda_b = 0.0


    # 用 test_only=True 时选择跑 val 还是 test
    eval_split = "test"

    # =========================
    # Optimizer
    # =========================
    optim_type = "adamw"
    learning_rate = 1e-6          # backbone lr
    new_module_lr = 1e-5          # 新模块 lr
    lr_update = 10
    weight_decay = 0.2
    decay_power = 1
    max_epoch = 10
    max_steps = None
    warmup_steps = 2000
    end_lr = 0
    lr_mult_head = 5
    lr_mult_cross_modal = 5

    # =========================
    # Downstream
    # =========================
    get_recall_metric = False

    # =========================
    # Trainer
    # =========================
    resume_from = None
    fast_dev_run = False
    val_check_interval = 1.0

    test_only = False
    checkpoint = "PATH"

    # =========================
    # Validation evaluation
    # =========================
    run_val_each_epoch = True
    val_eval_start_epoch = 0
    auto_test_after_train = False
    save_all_epoch_ckpt = True

    # =========================
    # Environment
    # =========================
    data_root = "D:/PyCharms/datasets"
    log_dir = "D:/PyCharms/logs"
    loss_csv_interval = 10
    per_gpu_batchsize = 64
    num_gpus = 1
    num_nodes = 1
    load_path = ""
    num_workers = 0
    precision = 32

    # =========================
    # Retrieval
    # =========================
    direction = "i2t"
    lambda_softmax = 0.4




@ex_test.config
def config():
    exp_name = "finetune_irtr"
    seed = 0
    datasets = "f30k"
    loss_names = _loss_names({"irtr": 1})
    batch_size = 64
    margin = 0.1
    task_ids = None

    # =========================
    # Image / Backbone
    # =========================
    image_size = 224
    patch_size = 32
    image_only = False
    clip_name = "ViT-B/32"
    clip_model_path = "D:/PyCharms/ViT-B-32.pt"
    use_apse_transform = True

    # =========================
    # Text
    # =========================
    max_text_len = 77
    tokenizer = "clip"
    vocab_size = 30522
    whole_word_masking = False
    mlm_prob = 0.15

    # =========================
    # Pre-generated multi-perspective image descriptions
    # =========================
    use_decoupled_text = True
    strict_decoupled = True
    f30k_decoupled_jsonl = "D:/PyCharms/datasets/f30k/f30k_qwen_decoupled.jsonl"
    coco_decoupled_jsonl = "D:/PyCharms/datasets/coco/coco_qwen_decoupled.jsonl"

    # =========================
    # Mode
    # =========================
    train_type = "TG_HGB_APSE"
    use_prompt_pool = False
    use_granular_ball = True
    use_scale_attention = True

    num_coarse_anchors = 6
    topk_fission = 3
    children_per_parent = 2
    gb_tau = 1.0
    gb_scale_alpha = 0.6
    num_heads_ball = 12

    # =========================
    # Freeze / unfreeze
    # =========================
    train_stage = 1
    unfreeze_visual_blocks = 2
    unfreeze_text = False
    unfreeze_text_blocks = 1

    # =========================
    # Loss weights
    # =========================
    ball_lambda = 0.2
    aux_lambda = 0.01
    decouple_lambda = 0.0
    consistency_lambda = 0.0
    text_decouple_margin = 0.2

    # =========================
    # Optimizer
    # =========================
    optim_type = "adamw"
    learning_rate = 1e-6
    new_module_lr = 1e-5
    lr_update = 10
    weight_decay = 0.2
    decay_power = 1
    max_epoch = 10
    max_steps = None
    warmup_steps = 2000
    end_lr = 0
    lr_mult_head = 5
    lr_mult_cross_modal = 5


    #========================
    # new
    #======================
    use_all_captions_train = False
    full_finetune_clip = False
    use_final_fusion = True
    train_fusion_alpha = None
    eval_fusion_alpha = None
    eval_use_global_as_guide = True
    use_score_fusion = False
    use_score_fusion_loss = False
    score_lambda_g = 0.0
    score_lambda_e = 0.0
    score_lambda_b = 0.0
    eval_split = "test"

    # =========================
    # Trainer
    # =========================
    get_recall_metric = False
    resume_from = None
    fast_dev_run = False
    val_check_interval = 1.0

    test_only = True
    checkpoint = "PATH"

    data_root = "D:/PyCharms/datasets"
    log_dir = "D:/PyCharms/logs"
    loss_csv_interval = 10
    per_gpu_batchsize = 64
    num_gpus = 1
    num_nodes = 1
    load_path = ""
    num_workers = 0
    precision = 32

    direction = "i2t"
    lambda_softmax = 0.4
