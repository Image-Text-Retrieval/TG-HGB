import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import glob
import json
import tqdm
import functools
import numpy as np

from torch.utils.data.distributed import DistributedSampler
from einops import rearrange

from dist_utils import all_gather
import torch.nn.functional as F
from evaluation import i2t_SCAN, t2i_SCAN,i2t_SCAN_NN,t2i_SCAN_NN
import sys

def print_retrieval_table(split_name, method_name, r1, r5, r10, r1i, r5i, r10i):
    rsum = r1 + r5 + r10 + r1i + r5i + r10i
    print(
        f"[{split_name.upper()}] {method_name} | "
        f"I2T R@1 {r1:.1f} R@5 {r5:.1f} R@10 {r10:.1f} | "
        f"T2I R@1 {r1i:.1f} R@5 {r5i:.1f} R@10 {r10i:.1f} | "
        f"RSUM {rsum:.1f}"
    )
    return rsum

def clip_contrastive_loss(image_feats, text_feats, logit_scale):
    """
    image_feats: [B, D]
    text_feats:  [B, D]
    """
    logits_per_image = logit_scale * image_feats @ text_feats.t()
    logits_per_text = logits_per_image.t()

    gt = torch.arange(image_feats.size(0), device=image_feats.device)

    loss_i2t = F.cross_entropy(logits_per_image, gt)
    loss_t2i = F.cross_entropy(logits_per_text, gt)
    return (loss_i2t + loss_t2i) / 2

def child_local_compact_loss(patch_tokens, child_balls, child_membership, eps=1e-6):
    """
    patch_tokens: [B, L, D]
    child_balls: [B, C, D]
    child_membership: [B, L, C]
    """
    if patch_tokens is None or child_balls is None or child_membership is None:
        return None

    x = F.normalize(patch_tokens, dim=-1)
    c = F.normalize(child_balls, dim=-1)

    sim = torch.einsum("bld,bcd->blc", x, c)
    dist = 1.0 - sim

    loss = (child_membership * dist).sum() / (child_membership.sum() + eps)
    return loss

def compute_mlm(pl_module, batch):
    infer = pl_module.infer(batch, mask_text=True, mask_image=False)
    mlm_logits = pl_module.mlm_score(infer["text_feats"])
    mlm_labels = infer["text_labels"]

    mlm_loss = F.cross_entropy(
        mlm_logits.view(-1, pl_module.hparams.config["vocab_size"]),
        mlm_labels.view(-1),
        ignore_index=-100,
    )

    ret = {
        "mlm_loss": mlm_loss,
        "mlm_logits": mlm_logits,
        "mlm_labels": mlm_labels,
        "mlm_ids": infer["text_ids"],
    }

    phase = "train" if pl_module.training else "val"
    loss = getattr(pl_module, f"{phase}_mlm_loss")(ret["mlm_loss"])
    acc = getattr(pl_module, f"{phase}_mlm_accuracy")(
        ret["mlm_logits"], ret["mlm_labels"]
    )
    pl_module.log(f"mlm/{phase}/loss", loss)
    pl_module.log(f"mlm/{phase}/accuracy", acc)

    return ret

def compute_itm(pl_module, batch):
    pos_len = len(batch["text"]) // 2
    neg_len = len(batch["text"]) - pos_len
    itm_labels = torch.cat([torch.ones(pos_len), torch.zeros(neg_len)]).to(
        pl_module.device
    )
    itm_labels = itm_labels[torch.randperm(itm_labels.size(0))]

    itm_images = [
        torch.stack(
            [
                ti if itm_labels[i] == 1 else fi
                for i, (ti, fi) in enumerate(zip(bti, bfi))
            ]
        )
        for bti, bfi in zip(batch["image"], batch["false_image_0"])
    ]

    batch = {k: v for k, v in batch.items()}
    batch["image"] = itm_images

    infer = pl_module.infer(batch, mask_text=False, mask_image=False)

    itm_logits = pl_module.itm_score(infer["cls_feats"])
    itm_loss = F.cross_entropy(itm_logits, itm_labels.long())

    ret = {
        "itm_loss": itm_loss,
        "itm_logits": itm_logits,
        "itm_labels": itm_labels,
    }

    phase = "train" if pl_module.training else "val"
    loss = getattr(pl_module, f"{phase}_itm_loss")(ret["itm_loss"])
    acc = getattr(pl_module, f"{phase}_itm_accuracy")(
        ret["itm_logits"], ret["itm_labels"]
    )
    pl_module.log(f"itm/{phase}/loss", loss)
    pl_module.log(f"itm/{phase}/accuracy", acc)

    return ret

def compute_snli(pl_module, batch):
    infer = pl_module.infer(
        batch, mask_text=False, mask_image=False, 
    )
    snli_logits = pl_module.snli_classifier(infer["cls_feats"])

    snli_labels = batch["labels"]
    snli_labels = torch.tensor(snli_labels).to(pl_module.device).long()
    snli_loss = F.cross_entropy(snli_logits, snli_labels.view(-1))

    ret = {
        "snli_loss": snli_loss,
        "snli_logits": snli_logits,
        "snli_labels": snli_labels,
    }

    phase = "train" if pl_module.training else "val"

    if phase == "train":
        loss = getattr(pl_module, f"{phase}_snli_loss")(ret["snli_loss"])
        acc = getattr(pl_module, f"{phase}_snli_accuracy")(
            ret["snli_logits"], ret["snli_labels"]
        )
        pl_module.log(f"snli/{phase}/loss", loss)
        pl_module.log(f"snli/{phase}/accuracy", acc)
    else:
        dev_batches = [i for i, n in enumerate(batch["table_name"]) if "dev" in n]
        test_batches = [i for i, n in enumerate(batch["table_name"]) if "test" in n]

        if dev_batches:
            dev_loss = getattr(pl_module, f"dev_snli_loss")(
                F.cross_entropy(
                    ret["snli_logits"][dev_batches], ret["snli_labels"][dev_batches]
                )
            )
            dev_acc = getattr(pl_module, f"dev_snli_accuracy")(
                ret["snli_logits"][dev_batches], ret["snli_labels"][dev_batches]
            )
            pl_module.log(f"snli/dev/loss", dev_loss)
            pl_module.log(f"snli/dev/accuracy", dev_acc)
        if test_batches:
            test_loss = getattr(pl_module, f"test_snli_loss")(
                F.cross_entropy(
                    ret["snli_logits"][test_batches], ret["snli_labels"][test_batches]
                )
            )
            test_acc = getattr(pl_module, f"test_snli_accuracy")(
                ret["snli_logits"][test_batches], ret["snli_labels"][test_batches]
            )
            pl_module.log(f"snli/test/loss", test_loss)
            pl_module.log(f"snli/test/accuracy", test_acc)

    return ret

def compute_vqa(pl_module, batch):
    infer = pl_module.infer(batch, mask_text=False, mask_image=False)
    vqa_logits = pl_module.vqa_classifier(infer["cls_feats"])
    vqa_targets = torch.zeros(
        len(vqa_logits), pl_module.hparams.config["vqav2_label_size"]
    ).to(pl_module.device)

    vqa_labels = batch["vqa_labels"]
    vqa_scores = batch["vqa_scores"]

    for i, (_label, _score) in enumerate(zip(vqa_labels, vqa_scores)):
        for l, s in zip(_label, _score):
            vqa_targets[i, l] = s

    vqa_loss = (
        F.binary_cross_entropy_with_logits(vqa_logits, vqa_targets)
        * vqa_targets.shape[1]
    )  # https://github.com/jnhwkim/ban-vqa/blob/master/train.py#L19

    ret = {
        "vqa_loss": vqa_loss,
        "vqa_logits": vqa_logits,
        "vqa_targets": vqa_targets,
        "vqa_labels": vqa_labels,
        "vqa_scores": vqa_scores,
    }

    phase = "train" if pl_module.training else "val"
    loss = getattr(pl_module, f"{phase}_vqa_loss")(ret["vqa_loss"])
    score = getattr(pl_module, f"{phase}_vqa_score")(
        ret["vqa_logits"], ret["vqa_targets"]
    )
    pl_module.log(f"vqa/{phase}/loss", loss)
    pl_module.log(f"vqa/{phase}/score", score)

    return ret


def compute_nlvr2(pl_module, batch):
    infer1 = pl_module.infer(
        batch, mask_text=False, mask_image=False, image_token_type_idx=1
    )
    infer2 = pl_module.infer(
        batch, mask_text=False, mask_image=False, image_token_type_idx=2
    )

    cls_feats = torch.cat([infer1["cls_feats"], infer2["cls_feats"]], dim=-1)
    nlvr2_logits = pl_module.nlvr2_classifier(cls_feats)

    nlvr2_labels = batch["answers"]
    nlvr2_labels = torch.tensor(nlvr2_labels).to(pl_module.device).long()
    nlvr2_loss = F.cross_entropy(nlvr2_logits, nlvr2_labels.view(-1))

    ret = {
        "nlvr2_loss": nlvr2_loss,
        "nlvr2_logits": nlvr2_logits,
        "nlvr2_labels": nlvr2_labels,
    }

    phase = "train" if pl_module.training else "val"

    if phase == "train":
        loss = getattr(pl_module, f"{phase}_nlvr2_loss")(ret["nlvr2_loss"])
        acc = getattr(pl_module, f"{phase}_nlvr2_accuracy")(
            ret["nlvr2_logits"], ret["nlvr2_labels"]
        )
        pl_module.log(f"nlvr2/{phase}/loss", loss)
        pl_module.log(f"nlvr2/{phase}/accuracy", acc)
    else:
        dev_batches = [i for i, n in enumerate(batch["table_name"]) if "dev" in n]
        test_batches = [i for i, n in enumerate(batch["table_name"]) if "test" in n]

        if dev_batches:
            dev_loss = getattr(pl_module, f"dev_nlvr2_loss")(
                F.cross_entropy(
                    ret["nlvr2_logits"][dev_batches], ret["nlvr2_labels"][dev_batches]
                )
            )
            dev_acc = getattr(pl_module, f"dev_nlvr2_accuracy")(
                ret["nlvr2_logits"][dev_batches], ret["nlvr2_labels"][dev_batches]
            )
            pl_module.log(f"nlvr2/dev/loss", dev_loss)
            pl_module.log(f"nlvr2/dev/accuracy", dev_acc)
        if test_batches:
            test_loss = getattr(pl_module, f"test_nlvr2_loss")(
                F.cross_entropy(
                    ret["nlvr2_logits"][test_batches], ret["nlvr2_labels"][test_batches]
                )
            )
            test_acc = getattr(pl_module, f"test_nlvr2_accuracy")(
                ret["nlvr2_logits"][test_batches], ret["nlvr2_labels"][test_batches]
            )
            pl_module.log(f"nlvr2/test/loss", test_loss)
            pl_module.log(f"nlvr2/test/accuracy", test_acc)

    return ret


def compute_irtr(pl_module, batch):
    is_training_phase = pl_module.training

    _bs, _c, _h, _w = batch["image"][0].shape
    false_len = pl_module.hparams.config["draw_false_text"]
    text_ids = torch.stack(
        [batch[f"false_text_{i}_ids"] for i in range(false_len)], dim=1
    )
    text_masks = torch.stack(
        [batch[f"false_text_{i}_masks"] for i in range(false_len)], dim=1
    )
    text_labels = torch.stack(
        [batch[f"false_text_{i}_labels"] for i in range(false_len)], dim=1
    )

    text_ids = torch.cat([batch["text_ids"].unsqueeze(1), text_ids], dim=1)
    text_masks = torch.cat([batch["text_masks"].unsqueeze(1), text_masks], dim=1)
    text_labels = torch.cat([batch["text_labels"].unsqueeze(1), text_labels], dim=1)
    images = batch["image"][0].unsqueeze(1).expand(_bs, false_len + 1, _c, _h, _w)

    infer = pl_module.infer(
        {
            "image": [rearrange(images, "bs fs c h w -> (bs fs) c h w")],
            "text_ids": rearrange(text_ids, "bs fs tl -> (bs fs) tl"),
            "text_masks": rearrange(text_masks, "bs fs tl -> (bs fs) tl"),
            "text_labels": rearrange(text_labels, "bs fs tl -> (bs fs) tl"),
        }
    )
    score = pl_module.rank_output(infer["cls_feats"])[:, 0]
    score = rearrange(score, "(bs fs) -> bs fs", bs=_bs, fs=false_len + 1)
    answer = torch.zeros(_bs).to(score).long()
    irtr_loss = F.cross_entropy(score, answer)

    ret = {
        "irtr_loss": irtr_loss,
    }

    phase = "train" if pl_module.training else "val"
    irtr_loss = getattr(pl_module, f"{phase}_irtr_loss")(ret["irtr_loss"])

    pl_module.log(f"irtr/{phase}/irtr_loss", irtr_loss)

    return ret

def compute_contrastiveLoss(im, s, margin):
    # compute image-sentence score matrix
        scores = im.mm(s.t())
        diagonal = scores.diag().view(im.size(0), 1)
        d1 = diagonal.expand_as(scores)
        d2 = diagonal.t().expand_as(scores)

        # compare every diagonal score to scores in its column
        # caption retrieval
        cost_s = (margin + scores - d1).clamp(min=0)
        # compare every diagonal score to scores in its row
        # image retrieval
        cost_im = (margin + scores - d2).clamp(min=0)

        # clear diagonals
        mask = torch.eye(scores.size(0)) > .5
        I = mask
        if torch.cuda.is_available():
            I = I.cuda()
        cost_s = cost_s.masked_fill_(I, 0)
        cost_im = cost_im.masked_fill_(I, 0)

        # keep the maximum violating negative for each query
        
        cost_s = cost_s.max(1)[0]
        cost_im = cost_im.max(0)[0]

        return cost_s.sum() + cost_im.sum()

def l2norm(X, dim, eps=1e-8):
    """L2-normalize columns of X
    """
    norm = torch.pow(X, 2).sum(dim=dim, keepdim=True).sqrt() + eps
    X = torch.div(X, norm)
    return X

def focal_equal(attn, batch_size, queryL, sourceL):
    """
    consider the confidence g(x) for each fragment as equal
    sigma_{j} (xi - xj) = sigma_{j} xi - sigma_{j} xj
    attn: (batch, queryL, sourceL)
    """
    funcF = attn * sourceL - torch.sum(attn, dim=-1, keepdim=True)
    fattn = torch.where(funcF > 0, torch.ones_like(attn),
                        torch.zeros_like(attn))
    return fattn

def func_attention(query, context, smooth, eps=1e-8):
    """
    query: (n_context, queryL, d)
    context: (n_context, sourceL, d)
    """
    batch_size_q, queryL = query.size(0), query.size(1)
    batch_size, sourceL = context.size(0), context.size(1)


    # Get attention
    # --> (batch, d, queryL)
    queryT = torch.transpose(query, 1, 2)

    # (batch, sourceL, d)(batch, d, queryL)
    # --> (batch, sourceL, queryL)
    attn = torch.bmm(context, queryT)
    
    attn = nn.LeakyReLU(0.1)(attn)
    attn = l2norm(attn, 2)
    # --> (batch, queryL, sourceL)
    attn = torch.transpose(attn, 1, 2).contiguous()
    # --> (batch*queryL, sourceL)
    attn = attn.view(batch_size*queryL, sourceL)
    attn = nn.Softmax(1)(attn*smooth)
    # --> (batch, queryL, sourceL)
    attn = attn.view(batch_size, queryL, sourceL)
    # --> (batch, sourceL, queryL)
    attnT = torch.transpose(attn, 1, 2).contiguous()
    #print(attnT.shape)

    #pic = attnT[0][0].view(28, 28)
    #print(pic)
    #plt.matshow(pic.data.cpu().numpy(), cmap=plt.cm.Blues)
    #plt.savefig('3.jpg')
    #assert 1==0

    # --> (batch, d, sourceL)
    contextT = torch.transpose(context, 1, 2)
    # (batch x d x sourceL)(batch x sourceL x queryL)
    # --> (batch, d, queryL)
    weightedContext = torch.bmm(contextT, attnT)
    # --> (batch, queryL, d)
    weightedContext = torch.transpose(weightedContext, 1, 2)

    return weightedContext, attnT


'''#BFAN
def func_attention(query, context, smooth, eps=1e-8):
    """
    query: (n_context, queryL, d)
    context: (n_context, sourceL, d)
    """
    batch_size_q, queryL = query.size(0), query.size(1)
    batch_size, sourceL = context.size(0), context.size(1)


    # Get attention
    # --> (batch, d, queryL)
    queryT = torch.transpose(query, 1, 2)

    # (batch, sourceL, d)(batch, d, queryL)
    # --> (batch, sourceL, queryL)
    attn = torch.bmm(context, queryT)
    
    attn = nn.LeakyReLU(0.1)(attn)
    attn = l2norm(attn, 2)
    # --> (batch, queryL, sourceL)
    attn = torch.transpose(attn, 1, 2).contiguous()
    # --> (batch*queryL, sourceL)
    attn = attn.view(batch_size*queryL, sourceL)
    attn = nn.Softmax(1)(attn*smooth)
    # --> (batch, queryL, sourceL)
    attn = attn.view(batch_size, queryL, sourceL)

    #BFAN

    funcH = focal_equal(attn, batch_size, queryL, sourceL)

    tmp_attn = funcH * attn
    attn_sum = torch.sum(tmp_attn, dim=-1, keepdim=True)
    re_attn = tmp_attn / attn_sum



    # --> (batch, sourceL, queryL)
    re_attnT = torch.transpose(re_attn, 1, 2).contiguous()

    # --> (batch, d, sourceL)
    contextT = torch.transpose(context, 1, 2)
    # (batch x d x sourceL)(batch x sourceL x queryL)
    # --> (batch, d, queryL)
    weightedContext = torch.bmm(contextT, re_attnT)
    # --> (batch, queryL, d)
    weightedContext = torch.transpose(weightedContext, 1, 2)

    return weightedContext, re_attnT'''


def cosine_similarity(x1, x2, dim=1, eps=1e-8):
    """Returns cosine similarity between x1 and x2, computed along dim."""
    w12 = torch.sum(x1 * x2, dim)
    w1 = torch.norm(x1, 2, dim)
    w2 = torch.norm(x2, 2, dim)
    return (w12 / (w1 * w2).clamp(min=eps)).squeeze()

def xattn_score_i2t(images, captions):
    similarities = []
    n_image = images.size(0)
    n_caption = captions.size(0)

    for i in range(n_caption):
        cap_i = captions[i].unsqueeze(0)  # (1, d)
        cap_i_expand = cap_i.repeat(n_image, 1)  # (n_image, d)

        sim = F.cosine_similarity(images, cap_i_expand, dim=1)  # (n_image,)
        similarities.append(sim.unsqueeze(1))  # (n_image, 1)

    similarities = torch.cat(similarities, 1) # (n_image, n_caption)

    return similarities


def xattn_score_t2i(images, captions):
    similarities = []
    n_image = images.size(0)
    n_caption = captions.size(0)

    for i in range(n_caption):
        cap_i = captions[i].unsqueeze(0)  # (1, d)
        cap_i_expand = cap_i.repeat(n_image, 1)  # (n_image, d)

        sim = F.cosine_similarity(images, cap_i_expand, dim=1)  # (n_image,)
        similarities.append(sim.unsqueeze(1))  # (n_image, 1)

    similarities = torch.cat(similarities, 1)  # (n_image, n_caption)
    return similarities.T

def uni_score(images,captions):
    similarities = torch.mm(images, captions.T)
    image_norms = images.norm(dim=1, keepdim=True)  # (n_image, 1)
    caption_norms = captions.norm(dim=1, keepdim=True)  # (n_caption, 1)
    norm_matrix = torch.mm(image_norms, caption_norms.T)  # (n_image, n_caption)
    similarities = similarities / (norm_matrix + 1e-8)
    return similarities

def compute_SCAN(im, s, margin, direction,weight=None):
        # compute image-sentence score matrix
        if direction == 't2i':
            scores = xattn_score_t2i(im, s)

        elif direction == 'i2t':
            scores = xattn_score_i2t(im, s)

        elif direction=='unify':
            scores=uni_score(im,s)

        else:
            raise ValueError("unknown first norm type")
        diagonal = scores.diag().view(im.size(0), 1)
        d1 = diagonal.expand_as(scores)
        d2 = diagonal.t().expand_as(scores)
        # compare every diagonal score to scores in its column
        # caption retrieval
        cost_s = (margin + scores - d1).clamp(min=0)
        # compare every diagonal score to scores in its row
        # image retrieval
        cost_im = (margin + scores - d2).clamp(min=0)

        # clear diagonals
        mask = torch.eye(scores.size(0)) > .5
        I = mask
        if torch.cuda.is_available():
            I = I.cuda()
        cost_s = cost_s.masked_fill_(I, 0)
        cost_im = cost_im.masked_fill_(I, 0)

        # keep the maximum violating negative for each query
        cost_s = cost_s.max(1)[0]
        cost_im = cost_im.max(0)[0]

        if weight is not None:
            cost_s = cost_s*weight
            cost_im = cost_im*weight

        return cost_s.sum() + cost_im.sum()

def compute_irtr_basic(pl_module, batch):
    """
    Basic CLIP image-text retrieval objective:
    image_output_original <-> text_output_original
    Supports both 4-field and 10-field batches.
    """

    if len(batch) == 10:
        (
            images,
            original_caption,
            original_input_ids,
            global_caption,
            global_input_ids,
            background_caption,
            background_input_ids,
            entity_caption,
            entity_input_ids,
            ids,
        ) = batch
    else:
        images, original_caption, original_input_ids, ids = batch

    infer = pl_module.infer1(
        batch={
            "image": images,
            "caption": original_caption,
            "original_text_ids": original_input_ids,
        }
    )

    logit_scale = pl_module.logit_scale.exp()

    z_v = infer["image_output_original"]
    z_t = infer["text_output_original"]

    loss_global = clip_contrastive_loss(z_v, z_t, logit_scale)

    zero = loss_global.detach() * 0.0

    return {
        "irtr_loss": loss_global,
        "loss_global": loss_global,
        "loss_final": loss_global,

        # 杩欎簺缁?CSV 鏃ュ織鍏滃簳锛岄伩鍏?training_step 鍙栦笉鍒?key 鎶ラ敊
        "loss_ball_global": zero,
        "loss_ball_entity": zero,
        "loss_ball_bg": zero,
        "loss_text_decouple": zero,
        "loss_text_consistency": zero,
        "loss_ball_aux": zero,
    }


def score_fusion_contrastive_loss(
    z_v,
    z_t,
    z_bglo,
    z_be,
    z_bb,
    logit_scale,
    lambda_g=0.08,
    lambda_e=0.0,
    lambda_b=0.0,
    z_coarse=None,
    z_child=None,
    lambda_c=0.0,
    lambda_ch=0.0,
):
    z_v = F.normalize(z_v, dim=-1)
    z_t = F.normalize(z_t, dim=-1)
    z_bglo = F.normalize(z_bglo, dim=-1)
    z_be = F.normalize(z_be, dim=-1)
    z_bb = F.normalize(z_bb, dim=-1)

    sims = z_v @ z_t.t()

    if lambda_g != 0:
        sims = sims + lambda_g * (z_bglo @ z_t.t())

    # V1 legacy: coarse + child 鑱氬悎瀹炰綋鍒嗘敮
    if lambda_e != 0:
        sims = sims + lambda_e * (z_be @ z_t.t())

    # V2: coarse / child 鐙珛鍒嗘敮
    if z_coarse is not None and lambda_c != 0:
        z_coarse = F.normalize(z_coarse, dim=-1)
        sims = sims + lambda_c * (z_coarse @ z_t.t())

    if z_child is not None and lambda_ch != 0:
        z_child = F.normalize(z_child, dim=-1)
        sims = sims + lambda_ch * (z_child @ z_t.t())

    if lambda_b != 0:
        sims = sims + lambda_b * (z_bb @ z_t.t())

    logits = logit_scale * sims
    labels = torch.arange(logits.size(0), device=logits.device)

    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.t(), labels)

    return 0.5 * (loss_i2t + loss_t2i)


def granular_compact_loss(patch_tokens, raw_balls, membership, eps=1e-6):
    """
    patch_tokens: [B, L, D]
    raw_balls: [B, K+1, D]
    membership: [B, L, K+1]
    """
    if patch_tokens is None or raw_balls is None or membership is None:
        return None

    x = F.normalize(patch_tokens, dim=-1)
    b = F.normalize(raw_balls[:, :-1, :], dim=-1)      # 鍙害鏉熷疄浣撶悆
    m = membership[:, :, :-1]                          # [B, L, K]

    sim = torch.einsum("bld,bkd->blk", x, b)
    dist = 1.0 - sim

    loss = (m * dist).sum() / (m.sum() + eps)
    return loss


def bg_entity_decouple_loss(raw_balls, margin=0.2):
    """
    raw_balls: [B, K+1, D]
    The last ball is treated as the background ball.
    """
    b = F.normalize(raw_balls, dim=-1)
    entity = b[:, :-1, :]
    bg = b[:, -1:, :]

    sim = (entity * bg).sum(dim=-1)
    loss = F.relu(sim - margin).mean()
    return loss


def _zero_like(loss_ref):
    return loss_ref.detach() * 0.0


def _project_and_normalize(raw_feat, proj):
    z = raw_feat @ proj
    return F.normalize(z, dim=-1)


def _weighted_pool(ball_tokens, scales):
    """ball_tokens: [B, K, C], scales: [B, K]"""
    if ball_tokens is None or ball_tokens.size(1) == 0:
        return None
    w = torch.softmax(scales, dim=-1).unsqueeze(-1)
    return torch.sum(w * ball_tokens, dim=1)


def get_hierarchical_entity_features(pl_module, infer):
    """
    Slice coarse and child entity features from the hierarchical ball output.
    Expected order: [coarse entity balls, child balls, background ball].
    """
    num_coarse = pl_module.hparams.config.get("num_coarse_anchors", 6)
    topk = pl_module.hparams.config.get("topk_fission", 3)
    children_per_parent = pl_module.hparams.config.get("children_per_parent", 2)
    num_child = topk * children_per_parent

    ball_tokens = infer.get("attended_ball_tokens", None)
    if ball_tokens is None:
        ball_tokens = infer.get("raw_ball_tokens", None)
    scales = infer.get("ball_scales", None)

    if ball_tokens is None or scales is None:
        return None, None
    if ball_tokens.size(1) < num_coarse + num_child + 1:
        return None, None

    coarse_balls = ball_tokens[:, :num_coarse, :]
    child_balls = ball_tokens[:, num_coarse:num_coarse + num_child, :]
    coarse_scales = scales[:, :num_coarse]
    child_scales = scales[:, num_coarse:num_coarse + num_child]

    proj = pl_module.model.visual.proj
    coarse_raw = _weighted_pool(coarse_balls, coarse_scales)
    child_raw = _weighted_pool(child_balls, child_scales)

    z_coarse = _project_and_normalize(coarse_raw, proj)
    z_child = _project_and_normalize(child_raw, proj)
    return z_coarse, z_child


def parent_child_consistency_loss(ball_tokens, topk_idx, num_coarse, children_per_parent):
    """Encourage child balls to stay semantically close to their parent balls."""
    if ball_tokens is None or topk_idx is None:
        return None

    topk_idx = topk_idx.long()
    topk = topk_idx.size(1)
    num_child = topk * children_per_parent
    if ball_tokens.size(1) < num_coarse + num_child:
        return None

    coarse = F.normalize(ball_tokens[:, :num_coarse, :], dim=-1)
    child = F.normalize(ball_tokens[:, num_coarse:num_coarse + num_child, :], dim=-1)

    B, _, D = coarse.shape
    selected_parent = torch.gather(
        coarse,
        dim=1,
        index=topk_idx.unsqueeze(-1).expand(-1, -1, D),
    )
    selected_parent = selected_parent.unsqueeze(2).expand(
        -1, -1, children_per_parent, -1
    ).reshape(B, num_child, D)

    return (1.0 - torch.sum(selected_parent * child, dim=-1)).mean()


def sibling_separation_loss(ball_tokens, num_coarse, topk, children_per_parent, margin=0.7):
    """Encourage sibling child balls from the same parent to be different."""
    if ball_tokens is None:
        return None
    if children_per_parent != 2:
        return ball_tokens.sum() * 0.0

    num_child = topk * children_per_parent
    if ball_tokens.size(1) < num_coarse + num_child:
        return None

    child = F.normalize(ball_tokens[:, num_coarse:num_coarse + num_child, :], dim=-1)
    B, _, D = child.shape
    child = child.view(B, topk, children_per_parent, D)

    c1 = child[:, :, 0, :]
    c2 = child[:, :, 1, :]
    sim = torch.sum(c1 * c2, dim=-1)
    return F.relu(sim - margin).mean()

def apse_multi_view_clip_loss(z_v, text_views, logit_scale):
    """
    Full APSE multi-view CLIP loss.

    z_v:        [B, D]
    text_views: [B, 4, D]
                order = original / global / background / entity

    Each image has 4 positive texts.
    """
    B, V, D = text_views.shape
    device = z_v.device

    text_flat = text_views.reshape(B * V, D)  # [B*4, D]

    # image -> text, one image has 4 positive text views
    logits_i2t = logit_scale * z_v @ text_flat.t()  # [B, B*4]

    pos_mask = torch.zeros_like(logits_i2t, dtype=torch.bool)
    row_ids = torch.arange(B, device=device).unsqueeze(1)
    view_ids = torch.arange(V, device=device).unsqueeze(0)
    pos_cols = row_ids * V + view_ids
    pos_mask[row_ids.expand_as(pos_cols), pos_cols] = True

    pos_logits = logits_i2t.masked_fill(~pos_mask, -1e4)
    loss_i2t = -(
        torch.logsumexp(pos_logits, dim=1)
        - torch.logsumexp(logits_i2t, dim=1)
    ).mean()

    # text -> image, each text view maps back to its paired image
    logits_t2i = logit_scale * text_flat @ z_v.t()  # [B*4, B]
    target_img = torch.arange(B, device=device).repeat_interleave(V)
    loss_t2i = F.cross_entropy(logits_t2i, target_img)

    return 0.5 * (loss_i2t + loss_t2i)


def apse_multi_view_triplet_loss(z_v, text_views, margin=0.2):
    """
    Full APSE multi-view triplet loss with in-batch hard negatives.

    z_v:        [B, D]
    text_views: [B, 4, D]
    """
    B, V, D = text_views.shape
    device = z_v.device

    text_flat = text_views.reshape(B * V, D)  # [B*4, D]

    # image -> text
    sim_i2t = z_v @ text_flat.t()  # [B, B*4]

    pos_mask = torch.zeros_like(sim_i2t, dtype=torch.bool)
    row_ids = torch.arange(B, device=device).unsqueeze(1)
    view_ids = torch.arange(V, device=device).unsqueeze(0)
    pos_cols = row_ids * V + view_ids
    pos_mask[row_ids.expand_as(pos_cols), pos_cols] = True

    pos_i2t = sim_i2t.masked_fill(~pos_mask, 0.0).sum(dim=1) / V
    neg_i2t = sim_i2t.masked_fill(pos_mask, -1e4).max(dim=1).values
    loss_i2t = F.relu(margin - pos_i2t + neg_i2t).mean()

    # text -> image
    sim_t2i = text_flat @ z_v.t()  # [B*4, B]
    target_img = torch.arange(B, device=device).repeat_interleave(V)

    pos_t2i = sim_t2i[torch.arange(B * V, device=device), target_img]

    neg_mask = torch.ones_like(sim_t2i, dtype=torch.bool)
    neg_mask[torch.arange(B * V, device=device), target_img] = False
    neg_t2i = sim_t2i.masked_fill(~neg_mask, -1e4).max(dim=1).values

    loss_t2i = F.relu(margin - pos_t2i + neg_t2i).mean()

    return 0.5 * (loss_i2t + loss_t2i)



def compute_irtr_apse(pl_module, batch):
    """
    Full APSE-IPIK objective.

    Training:
        z_vp <-> original text
        z_vp <-> Global text
        z_vp <-> Background text
        z_vp <-> Entity text

    Loss:
        L_total = L_CLIP + L_triplet

    Eval/Test:
        only original text is used for retrieval evaluation.
    """

    if len(batch) != 10:
        raise ValueError(
            "compute_irtr_apse requires decoupled batch with 10 fields. "
            "Please set use_decoupled_text=True, strict_decoupled=True, "
            "and provide f30k_decoupled_jsonl."
        )

    (
        images,
        original_caption,
        original_input_ids,
        global_caption,
        global_input_ids,
        background_caption,
        background_input_ids,
        entity_caption,
        entity_input_ids,
        ids,
    ) = batch

    infer = pl_module.infer1(
        batch={
            "image": images,
            "caption": original_caption,
            "original_text_ids": original_input_ids,
            "global_text_ids": global_input_ids,
            "background_text_ids": background_input_ids,
            "entity_text_ids": entity_input_ids,
        }
    )

    logit_scale = pl_module.logit_scale.exp()

    # prompt-enhanced image feature
    z_vp = infer["image_output_original"]

    # original text feature
    z_t = infer["text_output_original"]

    if pl_module.training:
        z_tg = infer.get("text_output_global", None)
        z_tb = infer.get("text_output_background", None)
        z_te = infer.get("text_output_entity", None)

        if z_tg is None or z_tb is None or z_te is None:
            raise RuntimeError(
                "Full APSE-IPIK requires text_output_global, "
                "text_output_background, and text_output_entity. "
                "Check modal.py APSE branch and use_decoupled_text=True."
            )

        # [B, 4, D]
        # original / global / background / entity
        text_views = torch.stack([z_t, z_tg, z_tb, z_te], dim=1)

        loss_apse_clip = apse_multi_view_clip_loss(
            z_vp,
            text_views,
            logit_scale,
        )

        margin = pl_module.hparams.config.get("apse_triplet_margin", 0.2)
        loss_apse_triplet = apse_multi_view_triplet_loss(
            z_vp,
            text_views,
            margin=margin,
        )

        apse_clip_lambda = pl_module.hparams.config.get("apse_clip_lambda", 1.0)
        apse_triplet_lambda = pl_module.hparams.config.get("apse_triplet_lambda", 1.0)

        total_loss = (
            apse_clip_lambda * loss_apse_clip
            + apse_triplet_lambda * loss_apse_triplet
        )

        # view-wise logs only
        loss_original = clip_contrastive_loss(z_vp, z_t, logit_scale)
        loss_apse_global = clip_contrastive_loss(z_vp, z_tg, logit_scale)
        loss_apse_background = clip_contrastive_loss(z_vp, z_tb, logit_scale)
        loss_apse_entity = clip_contrastive_loss(z_vp, z_te, logit_scale)

    else:
        # eval/test loss only uses original caption;
        # retrieval evaluation also only uses original caption.
        loss_original = clip_contrastive_loss(z_vp, z_t, logit_scale)

        zero = loss_original.detach() * 0.0
        loss_apse_clip = loss_original
        loss_apse_triplet = zero
        loss_apse_global = zero
        loss_apse_background = zero
        loss_apse_entity = zero
        total_loss = loss_original

    zero = total_loss.detach() * 0.0

    return {
        "irtr_loss": total_loss,

        # Full APSE losses
        "loss_apse_clip": loss_apse_clip,
        "loss_apse_triplet": loss_apse_triplet,

        # View-wise logs
        "loss_original": loss_original,
        "loss_apse_global": loss_apse_global,
        "loss_apse_background": loss_apse_background,
        "loss_apse_entity": loss_apse_entity,

        # compatibility with your existing logs
        "loss_global": loss_original,
        "loss_final": loss_original,
        "loss_score": zero,
        "loss_ball_global": zero,
        "loss_ball_entity": zero,
        "loss_coarse_entity": zero,
        "loss_child_entity": zero,
        "loss_ball_bg": zero,
        "loss_parent_child": zero,
        "loss_sibling_sep": zero,
        "loss_compact": zero,
        "loss_child_local_compact": zero,
        "loss_bg_decouple": zero,
        "loss_text_decouple": zero,
        "loss_text_consistency": zero,
        "loss_ball_aux": zero,
    }


def compute_irtr_ball(pl_module, batch):
    """
    TG-HGB hierarchy-aware training objective.

    The visual side contains coarse entity balls, selected child balls, and
    a background ball. Entity supervision is therefore split across coarse,
    child, parent-child consistency, and sibling separation losses.
    """

    (
        images,
        original_caption,
        original_input_ids,
        global_caption,
        global_input_ids,
        background_caption,
        background_input_ids,
        entity_caption,
        entity_input_ids,
        ids,
    ) = batch

    infer = pl_module.infer1(
        batch={
            "image": images,
            "original_text_ids": original_input_ids,
            "global_text_ids": global_input_ids,
            "background_text_ids": background_input_ids,
            "entity_text_ids": entity_input_ids,
        }
    )

    logit_scale = pl_module.logit_scale.exp()

    # Main retrieval branch: final image feature <-> original caption
    z_v = infer["image_output_original"]
    z_t = infer["text_output_original"]
    z_v_final = infer.get("image_output_final", z_v)

    loss_global = clip_contrastive_loss(z_v, z_t, logit_scale)
    loss_final = clip_contrastive_loss(z_v_final, z_t, logit_scale)

    # Structure-aware semantic branches
    z_bglo = infer["image_output_ball_global"]
    z_be = infer["image_output_ball_entity"]
    z_bb = infer["image_output_ball_bg"]

    z_tg = infer["text_output_global"]
    z_te = infer["text_output_entity"]
    z_tb = infer["text_output_background"]

    loss_ball_global = clip_contrastive_loss(z_bglo, z_tg, logit_scale)
    loss_ball_bg = clip_contrastive_loss(z_bb, z_tb, logit_scale)

    loss_ball_entity = clip_contrastive_loss(z_be, z_te, logit_scale)

    z_coarse, z_child = get_hierarchical_entity_features(pl_module, infer)
    if z_coarse is None:
        loss_coarse_entity = loss_ball_entity
    else:
        loss_coarse_entity = clip_contrastive_loss(z_coarse, z_te, logit_scale)

    if z_child is None:
        loss_child_entity = loss_ball_entity
    else:
        loss_child_entity = clip_contrastive_loss(z_child, z_te, logit_scale)

    # Hierarchical fission regularization
    ball_tokens = infer.get("attended_ball_tokens", None)
    if ball_tokens is None:
        ball_tokens = infer.get("raw_ball_tokens", None)

    topk_idx = infer.get("topk_idx", None)
    num_coarse = pl_module.hparams.config.get("num_coarse_anchors", 6)
    topk = pl_module.hparams.config.get("topk_fission", 3)
    children_per_parent = pl_module.hparams.config.get("children_per_parent", 2)

    loss_parent_child = parent_child_consistency_loss(
        ball_tokens=ball_tokens,
        topk_idx=topk_idx,
        num_coarse=num_coarse,
        children_per_parent=children_per_parent,
    )
    if loss_parent_child is None:
        loss_parent_child = _zero_like(loss_final)

    loss_sibling_sep = sibling_separation_loss(
        ball_tokens=ball_tokens,
        num_coarse=num_coarse,
        topk=topk,
        children_per_parent=children_per_parent,
        margin=pl_module.hparams.config.get("sibling_sep_margin", 0.7),
    )
    if loss_sibling_sep is None:
        loss_sibling_sep = _zero_like(loss_final)

    loss_child_compact = child_local_compact_loss(
        patch_tokens=infer.get("patch_tokens_for_ball", None),
        child_balls=infer.get("child_balls_for_loss", None),
        child_membership=infer.get("child_membership_for_loss", None),
    )
    if loss_child_compact is None:
        loss_child_compact = _zero_like(loss_final)

    # Optional diagnostic losses. Defaults are 0.
    if pl_module.hparams.config.get("use_score_fusion_loss", False):
        loss_score = score_fusion_contrastive_loss(
            z_v=z_v,
            z_t=z_t,
            z_bglo=z_bglo,
            z_be=z_be,
            z_bb=z_bb,
            z_coarse=z_coarse,
            z_child=z_child,
            logit_scale=logit_scale,
            lambda_g=pl_module.hparams.config.get("score_lambda_g", 0.05),
            lambda_e=pl_module.hparams.config.get("score_lambda_e", 0.0),
            lambda_c=pl_module.hparams.config.get("score_lambda_c", 0.05),
            lambda_ch=pl_module.hparams.config.get("score_lambda_ch", 0.05),
            lambda_b=pl_module.hparams.config.get("score_lambda_b", 0.0),
        )
    else:
        loss_score = _zero_like(loss_final)

    raw_balls = infer.get("raw_ball_tokens", None)
    membership = infer.get("ball_membership", None)
    patch_tokens_for_ball = infer.get("patch_tokens_for_ball", None)

    if pl_module.hparams.config.get("compact_lambda", 0.0) > 0:
        loss_compact = granular_compact_loss(patch_tokens_for_ball, raw_balls, membership)
        if loss_compact is None:
            loss_compact = _zero_like(loss_final)
    else:
        loss_compact = _zero_like(loss_final)

    if pl_module.hparams.config.get("local_child_compact_lambda", 0.0) > 0:
        loss_child_local_compact = child_local_compact_loss(
            patch_tokens=infer.get("patch_tokens_for_ball", None),
            child_balls=infer.get("child_balls_for_loss", None),
            child_membership=infer.get("child_membership_for_loss", None),
        )
        if loss_child_local_compact is None:
            loss_child_local_compact = _zero_like(loss_final)
    else:
        loss_child_local_compact = _zero_like(loss_final)


    if pl_module.hparams.config.get("bg_decouple_lambda", 0.0) > 0 and raw_balls is not None:
        loss_bg_decouple = bg_entity_decouple_loss(
            raw_balls,
            margin=pl_module.hparams.config.get("bg_decouple_margin", 0.2),
        )
    else:
        loss_bg_decouple = _zero_like(loss_final)

    sim_eb = torch.sum(z_te * z_tb, dim=-1)
    margin_t = pl_module.hparams.config.get("text_decouple_margin", 0.2)
    loss_text_decouple = F.relu(sim_eb - margin_t).mean()

    z_mix = F.normalize(z_te + z_tb, dim=-1)
    loss_text_consistency = (1 - torch.sum(z_tg * z_mix, dim=-1)).mean()

    aux_loss = infer.get("ball_aux_loss", torch.tensor(0.0, device=z_v.device))

    # Total hierarchy-aware loss
    aux_lambda = pl_module.hparams.config.get("aux_lambda", 0.01)
    score_loss_lambda = pl_module.hparams.config.get("score_loss_lambda", 0.0)
    compact_lambda = pl_module.hparams.config.get("compact_lambda", 0.0)
    local_child_compact_lambda = pl_module.hparams.config.get("local_child_compact_lambda", 0.0)
    bg_decouple_lambda = pl_module.hparams.config.get("bg_decouple_lambda", 0.0)
    decouple_lambda = pl_module.hparams.config.get("decouple_lambda", 0.0)
    consistency_lambda = pl_module.hparams.config.get("consistency_lambda", 0.0)

    ball_global_lambda = pl_module.hparams.config.get("ball_global_lambda", 0.15)
    ball_entity_lambda = pl_module.hparams.config.get("ball_entity_lambda", 0.0)
    coarse_entity_lambda = pl_module.hparams.config.get("coarse_entity_lambda", 0.15)
    child_entity_lambda = pl_module.hparams.config.get("child_entity_lambda", 0.10)
    ball_bg_lambda = pl_module.hparams.config.get("ball_bg_lambda", 0.03)
    parent_child_lambda = pl_module.hparams.config.get("parent_child_lambda", 0.001)
    sibling_sep_lambda = pl_module.hparams.config.get("sibling_sep_lambda", 0.0005)

    total_loss = (
        loss_final
        + ball_global_lambda * loss_ball_global
        + ball_entity_lambda * loss_ball_entity
        + coarse_entity_lambda * loss_coarse_entity
        + child_entity_lambda * loss_child_entity
        + ball_bg_lambda * loss_ball_bg
        + parent_child_lambda * loss_parent_child
        + sibling_sep_lambda * loss_sibling_sep
        + aux_lambda * aux_loss
        + score_loss_lambda * loss_score
        + compact_lambda * loss_compact
        + local_child_compact_lambda * loss_child_local_compact
        + bg_decouple_lambda * loss_bg_decouple
        + decouple_lambda * loss_text_decouple
        + consistency_lambda * loss_text_consistency
    )

    return {
        "irtr_loss": total_loss,
        "loss_final": loss_final.detach(),
        "loss_score": loss_score.detach(),
        "loss_global": loss_global.detach(),
        "loss_ball_global": loss_ball_global.detach(),
        "loss_ball_entity": loss_ball_entity.detach(),
        "loss_coarse_entity": loss_coarse_entity.detach(),
        "loss_child_entity": loss_child_entity.detach(),
        "loss_ball_bg": loss_ball_bg.detach(),
        "loss_parent_child": loss_parent_child.detach(),
        "loss_sibling_sep": loss_sibling_sep.detach(),
        "loss_compact": loss_compact.detach(),
        "loss_child_local_compact": loss_child_local_compact.detach(),
        "loss_bg_decouple": loss_bg_decouple.detach(),
        "loss_text_decouple": loss_text_decouple.detach(),
        "loss_text_consistency": loss_text_consistency.detach(),
        "loss_ball_aux": aux_loss.detach() if torch.is_tensor(aux_loss) else aux_loss,
    }

def shard_xattn_i2t(images, captions, shard_size=16):

    n_im_shard = (len(images) - 1) // shard_size + 1
    n_cap_shard = (len(captions) - 1) // shard_size + 1
    d = np.zeros((len(images), len(captions)), dtype=np.float32) #鍒濆鍖栦竴涓煩闃电敤浜庡瓨鏀炬渶缁堢殑缁撴灉锛歜atch*batch
    for i in range(n_im_shard): #閬嶅巻姣忎竴涓浘鍍忛樁娈碉紝姣忔shard_size涓猧mage_feature
        im_start, im_end = shard_size * i, min(shard_size * (i + 1), len(images))
        for j in range(n_cap_shard):
            sys.stdout.write('\r>> shard_xattn_i2t batch (%d,%d)' % (i, j))
            cap_start, cap_end = shard_size * j, min(shard_size * (j + 1), len(captions))
            im = torch.from_numpy(images[im_start:im_end]).cuda()
            s = torch.from_numpy(captions[cap_start:cap_end]).cuda()
            sim = xattn_score_i2t(im, s)
            d[im_start:im_end, cap_start:cap_end] = sim.data.cpu().numpy()
    sys.stdout.write('\n')
    return d #杩斿洖鐩镐技搴︾煩闃?
def shard_xattn_t2i(images, captions, shard_size=128):

    n_im_shard = (len(images) - 1) // shard_size + 1
    n_cap_shard = (len(captions) - 1) // shard_size + 1
    d = np.zeros((len(images), len(captions)), dtype=np.float32)  # 鍒濆鍖栦竴涓煩闃电敤浜庡瓨鏀炬渶缁堢殑缁撴灉锛?000*5000
    for i in range(n_im_shard):  # 閬嶅巻姣忎竴涓浘鍍忛樁娈碉紝姣忔128涓猧mage_feature
        im_start, im_end = shard_size * i, min(shard_size * (i + 1), len(images))
        for j in range(n_cap_shard):
            sys.stdout.write('\r>> shard_xattn_i2t batch (%d,%d)' % (i, j))
            cap_start, cap_end = shard_size * j, min(shard_size * (j + 1), len(captions))
            im = torch.from_numpy(images[im_start:im_end]).cuda()
            s = torch.from_numpy(captions[cap_start:cap_end]).cuda()
            sim = xattn_score_i2t(im, s).T
            d[im_start:im_end, cap_start:cap_end] = sim.data.cpu().numpy()
    sys.stdout.write('\n')
    return d  # 杩斿洖鐩镐技搴︾煩闃?
def shard_xattn_uni(images, captions, shard_size=128):

    n_im_shard = (len(images) - 1) // shard_size + 1
    n_cap_shard = (len(captions) - 1) // shard_size + 1
    d = np.zeros((len(images), len(captions)), dtype=np.float32)  # 鍒濆鍖栦竴涓煩闃电敤浜庡瓨鏀炬渶缁堢殑缁撴灉锛?000*5000
    for i in range(n_im_shard):  # 閬嶅巻姣忎竴涓浘鍍忛樁娈碉紝姣忔128涓猧mage_feature
        im_start, im_end = shard_size * i, min(shard_size * (i + 1), len(images))
        for j in range(n_cap_shard):
            sys.stdout.write('\r>> shard_xattn_uni batch (%d,%d)' % (i, j))
            cap_start, cap_end = shard_size * j, min(shard_size * (j + 1), len(captions))
            im = torch.from_numpy(images[im_start:im_end]).cuda()
            s = torch.from_numpy(captions[cap_start:cap_end]).cuda()
            sim = uni_score(im, s)
            d[im_start:im_end, cap_start:cap_end] = sim.data.cpu().numpy()
    sys.stdout.write('\n')
    return d  # 杩斿洖鐩镐技搴︾煩闃?

def compute_sims_by_direction(images, captions, direction="i2t", shard_size=128):
    if direction == "i2t":
        return shard_xattn_i2t(images, captions, shard_size=shard_size)
    elif direction == "t2i":
        return shard_xattn_t2i(images, captions, shard_size=shard_size)
    else:
        return shard_xattn_uni(images, captions, shard_size=shard_size)


@torch.no_grad()
def compute_irtr_eval(pl_module, split="test"):
    if split == "val":
        dataloader = pl_module.trainer.datamodule.val_dataloader()
    else:
        dataloader = pl_module.trainer.datamodule.test_dataloader()

    img_global_embs = None
    img_ball_global_embs = None
    img_entity_embs = None
    img_coarse_embs = None
    img_child_embs = None
    img_bg_embs = None
    cap_embs = None

    use_score_fusion = pl_module.hparams.config.get("use_score_fusion", False)

    lambda_g = pl_module.hparams.config.get("score_lambda_g", 0.0)
    lambda_e = pl_module.hparams.config.get("score_lambda_e", 0.0)
    lambda_c = pl_module.hparams.config.get("score_lambda_c", 0.0)
    lambda_ch = pl_module.hparams.config.get("score_lambda_ch", 0.0)
    lambda_b = pl_module.hparams.config.get("score_lambda_b", 0.0)

    for batch in dataloader:
        if len(batch) == 10:
            (
                images,
                caption,
                input_ids,
                global_caption,
                global_input_ids,
                background_caption,
                background_input_ids,
                entity_caption,
                entity_input_ids,
                ids,
            ) = batch

            infer = pl_module.infer1(batch={
                "image": images,
                "caption": caption,
                "original_text_ids": input_ids,
                "global_text_ids": global_input_ids,
                "background_text_ids": background_input_ids,
                "entity_text_ids": entity_input_ids,
            })

        else:
            images, caption, input_ids, ids = batch

            infer = pl_module.infer1(batch={
                "image": images,
                "caption": caption,
                "original_text_ids": input_ids,
            })

        cap_emb = infer["text_output_original"]

        if pl_module.hparams.config.get("use_final_fusion", False):
            img_global = infer.get("image_output_final", infer["image_output_original"])
        else:
            img_global = infer["image_output_original"]

        img_ball_global = infer.get("image_output_ball_global", img_global)
        img_entity = infer.get("image_output_ball_entity", img_global)
        img_coarse = infer.get("image_output_ball_coarse", img_entity)
        img_child = infer.get("image_output_ball_child", img_entity)
        img_bg = infer.get("image_output_ball_bg", img_global)

        if img_global_embs is None:
            n = len(dataloader.dataset)
            d = img_global.size(1)

            img_global_embs = np.zeros((n, d), dtype=np.float32)
            img_ball_global_embs = np.zeros((n, d), dtype=np.float32)
            img_entity_embs = np.zeros((n, d), dtype=np.float32)
            img_coarse_embs = np.zeros((n, d), dtype=np.float32)
            img_child_embs = np.zeros((n, d), dtype=np.float32)
            img_bg_embs = np.zeros((n, d), dtype=np.float32)
            cap_embs = np.zeros((n, cap_emb.size(1)), dtype=np.float32)

        img_global_embs[ids] = img_global.data.cpu().numpy().copy()
        img_ball_global_embs[ids] = img_ball_global.data.cpu().numpy().copy()
        img_entity_embs[ids] = img_entity.data.cpu().numpy().copy()
        img_coarse_embs[ids] = img_coarse.data.cpu().numpy().copy()
        img_child_embs[ids] = img_child.data.cpu().numpy().copy()
        img_bg_embs[ids] = img_bg.data.cpu().numpy().copy()
        cap_embs[ids] = cap_emb.data.cpu().numpy().copy()

    # Each image has 5 captions, so keep one image embedding per image.
    img_global_embs = np.array([img_global_embs[i] for i in range(0, len(img_global_embs), 5)])
    img_ball_global_embs = np.array([img_ball_global_embs[i] for i in range(0, len(img_ball_global_embs), 5)])
    img_entity_embs = np.array([img_entity_embs[i] for i in range(0, len(img_entity_embs), 5)])
    img_coarse_embs = np.array([img_coarse_embs[i] for i in range(0, len(img_coarse_embs), 5)])
    img_child_embs = np.array([img_child_embs[i] for i in range(0, len(img_child_embs), 5)])
    img_bg_embs = np.array([img_bg_embs[i] for i in range(0, len(img_bg_embs), 5)])

    direction = pl_module.hparams.config["direction"]

    sims_all = compute_sims_by_direction(
        img_global_embs,
        cap_embs,
        direction=direction,
        shard_size=128,
    )

    if use_score_fusion:
        if lambda_g != 0:
            sims_ball_global = compute_sims_by_direction(
                img_ball_global_embs,
                cap_embs,
                direction=direction,
                shard_size=128,
            )
            sims_all += np.float32(lambda_g) * sims_ball_global

        if lambda_e != 0:
            sims_entity = compute_sims_by_direction(
                img_entity_embs,
                cap_embs,
                direction=direction,
                shard_size=128,
            )
            sims_all += np.float32(lambda_e) * sims_entity

        if lambda_b != 0:
            sims_bg = compute_sims_by_direction(
                img_bg_embs,
                cap_embs,
                direction=direction,
                shard_size=128,
            )
            sims_all += np.float32(lambda_b) * sims_bg

        if lambda_c != 0:
            sims_coarse = compute_sims_by_direction(
                img_coarse_embs,
                cap_embs,
                direction=direction,
                shard_size=128,
            )
            sims_all += np.float32(lambda_c) * sims_coarse

        if lambda_ch != 0:
            sims_child = compute_sims_by_direction(
                img_child_embs,
                cap_embs,
                direction=direction,
                shard_size=128,
            )
            sims_all += np.float32(lambda_ch) * sims_child

        print(
            f"[Score Fusion][{split}] "
            f"lambda_g={lambda_g}, lambda_e={lambda_e}, "
            f"lambda_c={lambda_c}, lambda_ch={lambda_ch}, lambda_b={lambda_b}"
        )

    (r1, r5, r10, r20, r50, r70, r100, medr, meanr) = i2t_SCAN(sims_all)
    (r1i, r5i, r10i, r20i, r50i, r70i, r100i, medri, meanri) = t2i_SCAN(sims_all)

    method_name = pl_module.hparams.config.get("train_type", "Model")
    rsum = print_retrieval_table(split, method_name, r1, r5, r10, r1i, r5i, r10i)

    pl_module.log("i2t_r1", r1)
    pl_module.log("i2t_r5", r5)
    pl_module.log("i2t_r10", r10)
    pl_module.log("t2i_r1", r1i)
    pl_module.log("t2i_r5", r5i)
    pl_module.log("t2i_r10", r10i)
    pl_module.log("rsum", rsum, prog_bar=True)

    # 鍏堜繚鐣?best_irtr 鍚嶅瓧锛屽洜涓?run.py 閲?ModelCheckpoint 杩樺湪 monitor="best_irtr"
    pl_module.log("best_irtr", rsum, prog_bar=True)

    return (
        r1, r5, r10, r20, r50, r70, r100,
        r1i, r5i, r10i, r20i, r50i, r70i, r100i
    )

@torch.no_grad()
def compute_irtr_val(pl_module):
    return compute_irtr_eval(pl_module, split="val")

'==============================iaprtc12val/test========================'
@torch.no_grad()
def compute_irtr_val_nn(pl_module):
    val_dataloader = pl_module.trainer.datamodule.val_dataloader()
    img_embs = None
    cap_embs = None
    for (images, input_ids, ids) in val_dataloader:
        # make sure val logger is used
        # compute the embeddings
        infer = pl_module.infer1(batch={'image':images,
                                        'text_ids':input_ids,
                                                             })

        img_emb = infer['image_output2']
        cap_emb = infer['text_output2']

        if img_embs is None:
            img_embs = np.zeros((len(val_dataloader.dataset), img_emb.size(1)))
            cap_embs = np.zeros((len(val_dataloader.dataset), cap_emb.size(1)))

        # preserve the embeddings by copying from gpu and converting to numpy
        img_embs[ids] = img_emb.data.cpu().numpy().copy()
        cap_embs[ids] = cap_emb.data.cpu().numpy().copy()

    #img_embs = np.array([img_embs[i] for i in range(0, len(img_embs), 5)])
    if pl_module.hparams.config["direction"] == 'i2t':
        sims = shard_xattn_i2t(img_embs, cap_embs, shard_size=128)
    elif pl_module.hparams.config["direction"] == 'unify':
        sims = shard_xattn_i2t(img_embs, cap_embs, shard_size=128)
    else:
        sims = shard_xattn_uni(img_embs, cap_embs, shard_size=128)
    sims_all = sims


    (r1, r5, r10, r20, r50, r70, r100, medr, meanr) = i2t_SCAN_NN(sims_all)
    (r1i, r5i, r10i, r20i, r50i, r70i, r100i, medri, meanri) = t2i_SCAN_NN(sims_all)
    pl_module.log('best_irtr', (r1+r1i))
    return (r1, r5, r10, r20, r50, r70, r100, r1i, r5i, r10i, r20i, r50i, r70i, r100i)

'=======================iaprtc12test=========================='
@torch.no_grad()
def compute_irtr_test_nn(pl_module):
    val_dataloader = pl_module.trainer.datamodule.test_dataloader()
    img_embs = None
    cap_embs = None
    for (images, input_ids, ids) in val_dataloader:
        # make sure val logger is used
        # compute the embeddings
        infer = pl_module.infer1(batch={'image':images,
                                        'text_ids':input_ids,
                                                             })
        #鍙杘utput1:绾鐨刢lip杈撳嚭鐢ㄤ簬zero-shot
        img_emb = infer['image_output2']
        cap_emb = infer['text_output2']

        if img_embs is None:
            img_embs = np.zeros((len(val_dataloader.dataset), img_emb.size(1)))
            cap_embs = np.zeros((len(val_dataloader.dataset), cap_emb.size(1)))

        # preserve the embeddings by copying from gpu and converting to numpy
        img_embs[ids] = img_emb.data.cpu().numpy().copy()
        cap_embs[ids] = cap_emb.data.cpu().numpy().copy()

    #img_embs = np.array([img_embs[i] for i in range(0, len(img_embs), 5)])
    if pl_module.hparams.config["direction"] == 'i2t':
        sims = shard_xattn_i2t(img_embs, cap_embs, shard_size=128)
    elif pl_module.hparams.config["direction"] == 'unify':
        sims = shard_xattn_i2t(img_embs, cap_embs, shard_size=128)
    else:
        sims = shard_xattn_uni(img_embs, cap_embs, shard_size=128)
    sims_all = sims


    (r1, r5, r10, r20, r50, r70, r100, medr, meanr) = i2t_SCAN_NN(sims_all)
    (r1i, r5i, r10i, r20i, r50i, r70i, r100i, medri, meanri) = t2i_SCAN_NN(sims_all)
    pl_module.log('best_irtr', (r1+r1i))
    return (r1, r5, r10, r20, r50, r70, r100, r1i, r5i, r10i, r20i, r50i, r70i, r100i)

@torch.no_grad()
def compute_irtr_test(pl_module):
    split = pl_module.hparams.config.get("eval_split", "test")
    return compute_irtr_eval(pl_module, split=split)

@torch.no_grad()
def compute_irtr_test_zero_shot(pl_module):
    val_dataloader = pl_module.trainer.datamodule.test_dataloader()
    img_embs = None
    cap_embs = None
    for (images, input_ids, ids) in val_dataloader:
        # make sure val logger is used
        # compute the embeddings
        infer = pl_module.infer1(batch={'image':images,
                                        'text_ids':input_ids,
                                                             })

        img_emb = infer['image_output2']
        cap_emb = infer['text_output2']

        if img_embs is None:
            img_embs = np.zeros((len(val_dataloader.dataset), img_emb.size(1)))
            cap_embs = np.zeros((len(val_dataloader.dataset), cap_emb.size(1)))

        # preserve the embeddings by copying from gpu and converting to numpy
        img_embs[ids] = img_emb.data.cpu().numpy().copy()
        cap_embs[ids] = cap_emb.data.cpu().numpy().copy()

    #img_embs = np.array([img_embs[i] for i in range(0, len(img_embs), 5)])
    if pl_module.hparams.config["direction"] == 'i2t':
        sims = shard_xattn_i2t(img_embs, cap_embs, shard_size=128)
    elif pl_module.hparams.config["direction"] == 'unify':
        sims = shard_xattn_i2t(img_embs, cap_embs, shard_size=128)
    else:
        sims = shard_xattn_uni(img_embs, cap_embs, shard_size=128)
    sims_all = sims


    (r1, r5, r10, r20, r50, r70, r100, medr, meanr) = i2t_SCAN(sims_all)
    (r1i, r5i, r10i, r20i, r50i, r70i, r100i, medri, meanri) = t2i_SCAN(sims_all)


    pl_module.log('best_irtr', (r1+r1i))

    return (r1, r5, r10, r20, r50, r70, r100, r1i, r5i, r10i, r20i, r50i, r70i, r100i)



@torch.no_grad()
def compute_irtr_recall(pl_module):
    text_dset = pl_module.trainer.datamodule.dms[0].make_no_false_val_dset()
    text_dset.tokenizer = pl_module.trainer.datamodule.dms[0].tokenizer
    text_loader = torch.utils.data.DataLoader(
        text_dset,
        batch_size=64,
        num_workers=pl_module.hparams.config["num_workers"],
        pin_memory=True,
        collate_fn=functools.partial(
            text_dset.collate,
            mlm_collator=pl_module.trainer.datamodule.dms[0].mlm_collator,
        ),
    )

    image_dset = pl_module.trainer.datamodule.dms[0].make_no_false_val_dset(
        image_only=True
    )
    image_dset.tokenizer = pl_module.trainer.datamodule.dms[0].tokenizer
    dist_sampler = DistributedSampler(image_dset, shuffle=False)
    image_loader = torch.utils.data.DataLoader(
        image_dset,
        batch_size=1,
        num_workers=pl_module.hparams.config["num_workers"],
        sampler=dist_sampler,
        pin_memory=True,
        collate_fn=functools.partial(
            image_dset.collate,
            mlm_collator=pl_module.trainer.datamodule.dms[0].mlm_collator,
        ),
    )

    #TODO: speed up the process by caching text/image features
    text_preload = list()
    for _b in tqdm.tqdm(text_loader, desc="text prefetch loop"):
        text_preload.append(
            {
                "text_ids": _b["text_ids"].to(pl_module.device),
                "text_masks": _b["text_masks"].to(pl_module.device),
                "text_labels": _b["text_labels"].to(pl_module.device),
                "img_index": _b["img_index"],
            }
        )

    tiids = list()
    for pre in text_preload:
        tiids += pre["img_index"]
    tiids = torch.tensor(tiids)

    image_preload = list()
    for _b in tqdm.tqdm(image_loader, desc="image prefetch loop"):
        image_preload.append((_b['image'][0], _b["img_index"][0]))

    rank_scores = list()
    rank_iids = list()

    for img_batch in tqdm.tqdm(image_preload, desc="rank loop"):
        _im, _iid = img_batch

        img_batch_score = list()
        for txt_batch in text_preload:
            fblen = len(txt_batch["text_ids"])
            im = _im.repeat(fblen, 1, 1, 1).to(device=txt_batch['text_ids'].device)

            with torch.cuda.amp.autocast():
                score = pl_module.rank_output(
                    pl_module.infer(
                        {
                            "text_ids": txt_batch["text_ids"],
                            "text_masks": txt_batch["text_masks"],
                            "text_labels": txt_batch["text_labels"],
                        },
                        img=im,
                    )["cls_feats"]
                )[:, 0]

            img_batch_score.append(score)

        img_batch_score = torch.cat(img_batch_score)
        rank_scores.append(img_batch_score.cpu().tolist())
        rank_iids.append(_iid)

    torch.distributed.barrier()
    gather_rank_scores = all_gather(rank_scores)
    gather_rank_iids = all_gather(rank_iids)

    iids = torch.tensor(gather_rank_iids)
    iids = iids.view(-1)
    scores = torch.tensor(gather_rank_scores)
    scores = scores.view(len(iids), -1)

    topk10 = scores.topk(10, dim=1)
    topk5 = scores.topk(5, dim=1)
    topk1 = scores.topk(1, dim=1)
    topk10_iids = tiids[topk10.indices]
    topk5_iids = tiids[topk5.indices]
    topk1_iids = tiids[topk1.indices]

    tr_r10 = (iids.unsqueeze(1) == topk10_iids).float().max(dim=1)[0].mean()
    tr_r5 = (iids.unsqueeze(1) == topk5_iids).float().max(dim=1)[0].mean()
    tr_r1 = (iids.unsqueeze(1) == topk1_iids).float().max(dim=1)[0].mean()

    topk10 = scores.topk(10, dim=0)
    topk5 = scores.topk(5, dim=0)
    topk1 = scores.topk(1, dim=0)
    topk10_iids = iids[topk10.indices]
    topk5_iids = iids[topk5.indices]
    topk1_iids = iids[topk1.indices]

    ir_r10 = (tiids.unsqueeze(0) == topk10_iids).float().max(dim=0)[0].mean()
    ir_r5 = (tiids.unsqueeze(0) == topk5_iids).float().max(dim=0)[0].mean()
    ir_r1 = (tiids.unsqueeze(0) == topk1_iids).float().max(dim=0)[0].mean()

    return (ir_r1, ir_r5, ir_r10, tr_r1, tr_r5, tr_r10)


def init_weights(module):
    if isinstance(module, (nn.Linear, nn.Embedding)):
        module.weight.data.normal_(mean=0.0, std=0.02)
    elif isinstance(module, nn.LayerNorm):
        module.bias.data.zero_()
        module.weight.data.fill_(1.0)

    if isinstance(module, nn.Linear) and module.bias is not None:
        module.bias.data.zero_()


def vqa_test_step(pl_module, batch, output):
    try:
        id2answer = (
            pl_module.trainer.datamodule.dm_dicts["vqa_trainval"].id2answer
            if "vqa_trainval" in pl_module.trainer.datamodule.dm_dicts
            else pl_module.trainer.datamodule.dm_dicts["vqa"].id2answer
        )
    except:
        id2answer = (
            pl_module.trainer.datamodule.dm_dicts["gqa_test"].id2answer
            if "gqa_test" in pl_module.trainer.datamodule.dm_dicts
            else pl_module.trainer.datamodule.dm_dicts["gqa"].id2answer
        )
        vqa_logits = output["vqa_logits"]
        vqa_preds = vqa_logits.argmax(dim=-1)
        vqa_preds = [id2answer[pred.item()] for pred in vqa_preds]
        questions = batch["text"]
        qids = batch["qid"]
        return {"qids": qids, "preds": vqa_preds, "gqa": True}
    vqa_logits = output["vqa_logits"]
    vqa_preds = vqa_logits.argmax(dim=-1)
    vqa_preds = [id2answer[pred.item()] for pred in vqa_preds]
    questions = batch["text"]
    qids = batch["qid"]
    return {"qids": qids, "preds": vqa_preds, "gqa": False}


def arc_test_step(pl_module, batch, output):
    return output


def vqa_test_wrapup(outs, model_name):
    rank = torch.distributed.get_rank()
    qids, preds = list(), list()
    gqa = False
    for out in outs:
        qids += out["qids"]
        preds += out["preds"]
        gqa = out['gqa']

    rets = list()
    for qid, pred in zip(qids, preds):
        if gqa:
            rets.append({"questionId": qid, "prediction": pred})
        else:
            rets.append({"question_id": qid, "answer": pred})
    with open(f"vqa_submit_{rank}.json", "w") as fp:
        json.dump(rets, fp, indent=4)

    torch.distributed.barrier()

    if rank == 0:
        jsons = list()
        paths = list(glob.glob("vqa_submit_*.json"))
        for path in paths:
            with open(path, "r") as fp:
                jsons += json.load(fp)
        os.makedirs("result", exist_ok=True)
        with open(f"result/vqa_submit_{model_name}.json", "w") as fp:
            json.dump(jsons, fp, indent=4)

    torch.distributed.barrier()
    os.remove(f"vqa_submit_{rank}.json")


def arc_test_wrapup(outs, caplen, model_name):
    rank = torch.distributed.get_rank()
    iids, captions = list(), list()
    for out in outs:
        iids += out["iid"]
        captions += out["captions"]

    rets = list()
    for iid, caption in zip(iids, captions):
        rets.append({"image_id": iid, "caption": caption})
    with open(f"coco_cap_len{caplen}_{rank}.json", "w") as fp:
        json.dump(rets, fp, indent=4)

    torch.distributed.barrier()

    if rank == 0:
        jsons = list()
        paths = list(glob.glob(f"coco_cap_len{caplen}_*.json"))
        for path in paths:
            with open(path, "r") as fp:
                jsons += json.load(fp)
        os.makedirs("result/arc", exist_ok=True)
        jsons = sorted(jsons, key=lambda x: x["image_id"])
        with open(f"result/arc/coco_cap_{model_name}_len{caplen}.json", "w") as fp:
            json.dump(jsons, fp, indent=4)

    torch.distributed.barrier()
    os.remove(f"coco_cap_len{caplen}_{rank}.json")

class VarianceLoss(nn.Module):
    """
    Compute Variance Loss
    """
    def __init__(self):
        super(VarianceLoss, self).__init__()
        self.mse = nn.MSELoss(reduce=True, size_average=True)

    # sims (K,K)
    def forward(self, vv): #vv鍥惧儚鍘熷瀷涔嬮棿鐨勭浉浼煎害鐭╅樀
        K = vv.size(0)
        label = torch.zeros(vv.shape).cuda()
        mask = 1 - torch.eye(K).cuda()
        vv_m = mask * vv
        loss = self.mse(vv_m, label)  #鎰忓懗鐫€浣块潪瀵硅绾垮厓绱狅紙涓嶅悓鍘熷瀷涔嬮棿鐨勭浉浼煎害锛夋帴杩?0

        return loss

class UncertaintyAwareLoss(nn.Module):
    """
    Compute UncertaintyAwareLoss
    """
    def __init__(self, tau=5):
        super(UncertaintyAwareLoss, self).__init__()
        self.tau = tau
        self.mse = nn.MSELoss(reduce=True, size_average=True)
        self.relu = nn.ReLU(inplace=True)

    # sims (K,K)
    def forward(self, sims, sim_K, lambda_=0.00005):
        BS = sims.size(0)
        K = sim_K.size(1)
        mask = 1 - torch.eye(BS).cuda() #瀵硅绾夸负0锛屽叾浣欎负1
        soft_label = (sims * mask).mean(1, keepdim=True)
        E = torch.exp(sim_K / self.tau)
        alpha = E + 1
        S = torch.sum(alpha, dim=1, keepdim=True)
        U = K / S
        scale = (1 - U).mean() / soft_label.mean()
        # ce loss
        loss = self.mse(1 - U, scale * soft_label)
        return loss

def f(u,k=1.0):
    weight=torch.exp(-k*u)
    return weight

