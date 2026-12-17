"""
Shuffle PatchMix (SPM) for source-free domain adaptation.

Pulakurthi et al., "Shuffle PatchMix Augmentation with Confidence-Margin Weighted
Pseudo-Labels for Enhanced Source-Free Domain Adaptation", ICIP 2025.
Paper: https://arxiv.org/abs/2505.24216   Official code: https://github.com/PrasannaPulakurthi/SPM

SPM is built on AdaContrast and reuses its MoCo model, kNN pseudo-label refinement,
class-aware contrastive loss and diversity loss. Relative to AdaContrast it changes:
  1. the strong augmentation of the query/key views: Shuffle PatchMix
     (cfg.SPM.AUG_TYPE), with the Beta(alpha, beta) mixing parameter alpha annealed
     every epoch (cfg.SPM.CHANGE_ALPHA);
  2. the classification loss: per-sample confidence-margin weights on the
     pseudo-label CE, ramped in over cfg.SPM.SCHEDULE iterations;
  3. the training length: at least cfg.SPM.MIN_ITERATIONS iterations (small target
     domains such as Office-31 DSLR therefore run for more epochs).
The protocol follows the official SPM code: weak view = "plain", evaluation on the
deterministic "test" view, backbone lr x1 / bottleneck+classifier lr x10, constant lr,
and the reported accuracy is the direct prediction of the adapted model.
"""
import logging
import os.path as osp
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from src.data.augmentations.transforms_spm import (
    ShufflePatchMix,
    ShufflePatchMix_all,
    ShufflePatchMixOverlap,
    ShufflePatchMixOverlap_all,
)
from src.data.data_list import GaussianBlur, ImageList_idx_adacon, NCropsTransform
from src.methods.oh.adacontrast import AdaMoCo, calculate_acc, div, instance_loss
from src.models import network, shot_model
from src.utils.utils import AverageMeter, deepcopy_model

logger = logging.getLogger(__name__)

NORMALIZE = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

SPM_TRANSFORMS = {
    "shuffle_patch_mix": ShufflePatchMix,
    "shuffle_patch_mix_all": ShufflePatchMix_all,
    "shuffle_patch_mix_o": ShufflePatchMixOverlap,
    "shuffle_patch_mix_o_all": ShufflePatchMixOverlap_all,
}


# --------------------------------------------------------------------------- #
# Augmentations
# --------------------------------------------------------------------------- #
def get_augmentation(aug_type, cfg=None, alpha=None):
    if aug_type == "plain":
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            NORMALIZE,
        ])
    if aug_type == "test":
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            NORMALIZE,
        ])
    if aug_type == "moco-v2":  # AdaContrast's strong augmentation (ablation)
        mix = []
    elif aug_type in SPM_TRANSFORMS:
        mix = [SPM_TRANSFORMS[aug_type](
            patch_height=cfg.SPM.PATCH_HEIGHT,
            patch_width=cfg.SPM.PATCH_HEIGHT,
            mix_prob=cfg.SPM.MIX_PROB,
            alpha=alpha,
            beta=cfg.SPM.BETA_SPM,
        )]
    else:
        raise NotImplementedError(f"{aug_type} augmentation not implemented.")
    # moco-v2 with Shuffle PatchMix inserted before blur/flip (as in the SPM code)
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.2, 1.0)),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
        ]
        + mix
        + [
            transforms.RandomApply([GaussianBlur([0.1, 2.0])], p=0.5),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            NORMALIZE,
        ]
    )


def get_train_loader(cfg, txt_tar, alpha):
    """Weak view + two strong (SPM) views; rebuilt whenever alpha changes."""
    strong = lambda: get_augmentation(cfg.SPM.AUG_TYPE, cfg, alpha)  # noqa: E731
    train_transform = NCropsTransform([get_augmentation("plain"), strong(), strong()])
    dset = ImageList_idx_adacon(txt_tar, transform=train_transform)
    return DataLoader(dset, batch_size=cfg.TEST.BATCH_SIZE, shuffle=True,
                      num_workers=cfg.NUM_WORKERS, pin_memory=True, drop_last=True)


def get_test_loader(cfg, txt_test):
    dset = ImageList_idx_adacon(txt_test, transform=get_augmentation("test"))
    return DataLoader(dset, batch_size=cfg.TEST.BATCH_SIZE * 3, shuffle=False,
                      num_workers=cfg.NUM_WORKERS, pin_memory=True, drop_last=False)


# --------------------------------------------------------------------------- #
# Pseudo-labels: soft kNN over a feature/probability bank
# --------------------------------------------------------------------------- #
def get_distances(X, Y, dist_type="cosine"):
    if dist_type == "euclidean":
        return torch.cdist(X, Y)
    if dist_type == "cosine":
        return 1 - torch.matmul(F.normalize(X, dim=1), F.normalize(Y, dim=1).T)
    raise NotImplementedError(f"{dist_type} distance not implemented.")


@torch.no_grad()
def refine_predictions(features, banks, cfg):
    pred_probs = []
    for feats in features.split(64):
        distances = get_distances(feats, banks["features"], cfg.SPM.DIST_TYPE)
        _, idxs = distances.sort()
        idxs = idxs[:, : cfg.SPM.NUM_NEIGHBORS]
        pred_probs.append(banks["probs"][idxs, :].mean(1))
    pred_probs = torch.cat(pred_probs)
    return pred_probs.argmax(dim=1), pred_probs


@torch.no_grad()
def update_banks(banks, features, logits):
    start = banks["ptr"]
    end = start + len(features)
    idxs_replace = torch.arange(start, end).cuda() % len(banks["features"])
    banks["features"][idxs_replace, :] = features
    banks["probs"][idxs_replace, :] = F.softmax(logits, dim=1)
    banks["ptr"] = end % len(banks["features"])


def per_class_accuracy(gt, pred, num_classes):
    accs = []
    for c in range(num_classes):
        mask = gt == c
        if mask.any():
            accs.append((pred[mask] == c).float().mean().item() * 100)
    return np.array(accs)


@torch.no_grad()
def eval_and_build_banks(loader, model, cfg):
    """Evaluate on the test view and (re)initialise the kNN banks from it."""
    model.eval()
    features, logits, gt_labels = [], [], []
    for imgs, targets, _ in loader:
        feats, logits_cls = model(imgs.cuda(), cls_only=True, dset=cfg.SETTING.DATASET)
        features.append(feats)
        logits.append(logits_cls)
        gt_labels.append(targets.long().cuda())
    features, logits, gt_labels = torch.cat(features), torch.cat(logits), torch.cat(gt_labels)

    pred_labels = logits.argmax(dim=1)
    acc = (pred_labels == gt_labels).float().mean().item() * 100

    probs = F.softmax(logits, dim=1)
    bank_size = len(features) if cfg.SPM.BANK_SIZE < 0 else cfg.SPM.BANK_SIZE
    rand_idxs = torch.randperm(len(features)).cuda()
    banks = {
        "features": features[rand_idxs][:bank_size],
        "probs": probs[rand_idxs][:bank_size],
        "ptr": 0,
    }
    refined_labels, _ = refine_predictions(features, banks, cfg)
    refined_acc = (refined_labels == gt_labels).float().mean().item() * 100

    msg = f"Accuracy: {acc:.2f}% (kNN-refined pseudo-labels: {refined_acc:.2f}%)"
    if cfg.SETTING.DATASET == "VISDA-C":
        acc_cls = per_class_accuracy(gt_labels, pred_labels, cfg.class_num)
        acc = acc_cls.mean()
        msg = (f"Per-class mean accuracy: {acc:.2f}% | per class: "
               + " ".join(f"{a:.2f}" for a in acc_cls))
    return acc, banks, msg


# --------------------------------------------------------------------------- #
# Confidence-margin reweighting
# --------------------------------------------------------------------------- #
@torch.no_grad()
def confidence_margin_weights(probs, reweighting_type):
    top_probs, _ = torch.topk(probs, k=2, dim=1)
    c = top_probs[:, 0]                    # confidence
    m = top_probs[:, 0] - top_probs[:, 1]  # margin
    cm = c * m
    weights = {
        "c": c,
        "m": m,
        "cm": cm,
        "cm_exp_m": cm * torch.exp(m),
        "cm_exp_c": cm * torch.exp(c),
    }
    if reweighting_type not in weights:
        raise ValueError(f"Reweighting type '{reweighting_type}' not implemented")
    return weights[reweighting_type]


def ramp_weights(iteration, w, schedule):
    """w=1 until schedule[0], then step towards the CM weights by schedule[1]."""
    schedule_start, schedule_end = schedule
    if iteration <= schedule_start:
        scale = 0.0
    elif iteration > schedule_end:
        scale = 1.0
    else:
        step_size = 1 / ((schedule_end - schedule_start) // 10)
        scale = ((iteration - schedule_start) // 10) * step_size
    return w * scale + (1 - scale)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_epoch(train_loader, model, banks, optimizer, epoch, cfg):
    loss_meter = AverageMeter("Loss", ":.4f")
    top1_psd = AverageMeter("CLS-Acc@1", ":6.2f")
    model.train()
    CE = nn.CrossEntropyLoss(reduction="none")

    for i, (images, _, _) in enumerate(train_loader):
        images_w, images_q, images_k = (img.cuda() for img in images)
        step = i + epoch * len(train_loader)

        feats_w, logits_w = model(images_w, cls_only=True, dset=cfg.SETTING.DATASET)
        with torch.no_grad():
            pseudo_labels_w, probs_w = refine_predictions(feats_w, banks, cfg)

        _, logits_q, logits_ins, keys = model(images_q, images_k, dset=cfg.SETTING.DATASET)
        model.update_memory(keys, pseudo_labels_w)

        loss_ins, _ = instance_loss(
            logits_ins=logits_ins,
            pseudo_labels=pseudo_labels_w,
            mem_labels=model.mem_labels,
            contrast_type="class_aware",
        )

        if cfg.SPM.REWEIGHTING:
            w = confidence_margin_weights(probs_w, cfg.SPM.REWEIGHTING_TYPE)
            w = ramp_weights(step, w, cfg.SPM.SCHEDULE)
            loss_cls = (w * CE(logits_q, pseudo_labels_w)).mean()
        else:
            loss_cls = CE(logits_q, pseudo_labels_w).mean()
        top1_psd.update(calculate_acc(logits_q, pseudo_labels_w).item(), len(logits_q))

        loss_div = div(logits_q)

        loss = (cfg.SPM.LAMBDA_CLS * loss_cls
                + cfg.SPM.LAMBDA_INS * loss_ins
                + cfg.SPM.LAMBDA_DIV * loss_div)
        loss_meter.update(loss.item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # use the slow (momentum) model's features to update the neighbour space
        with torch.no_grad():
            mm = model.momentum_model
            feats_w = mm.netB(mm.netF(images_w))
            logits_w = mm.netC(feats_w)
        update_banks(banks, feats_w, logits_w)

    logging.info(f"Epoch {epoch}: loss {loss_meter.avg:.4f}, "
                 f"pseudo-label agreement {top1_psd.avg:.2f}%")


def train_target(cfg):
    txt_tar = open(cfg.t_dset_path).readlines()
    txt_test = open(cfg.test_dset_path).readlines()

    # source model (SHOT-style netF / netB / netC, as for the other methods here)
    if cfg.MODEL.ARCH[0:3] == "res":
        netF = network.ResBase(res_name=cfg.MODEL.ARCH).cuda()
    elif cfg.MODEL.ARCH[0:3] == "vgg":
        netF = network.VGGBase(vgg_name=cfg.MODEL.ARCH).cuda()
    netB = network.feat_bottleneck(type="bn", feature_dim=netF.in_features,
                                   bottleneck_dim=cfg.bottleneck).cuda()
    netC = network.feat_classifier(type="wn", class_num=cfg.class_num,
                                   bottleneck_dim=cfg.bottleneck).cuda()
    netF.load_state_dict(torch.load(cfg.output_dir_src + "/source_F.pt"))
    netB.load_state_dict(torch.load(cfg.output_dir_src + "/source_B.pt"))
    netC.load_state_dict(torch.load(cfg.output_dir_src + "/source_C.pt"))

    base_model = shot_model.OfficeHome_Shot_2(netF, netB, netC).cuda()
    momentum_model = deepcopy_model(base_model)
    model = AdaMoCo(base_model, momentum_model, cfg.bottleneck, cfg.class_num,
                    K=cfg.SPM.QUEUE_SIZE, m=cfg.SPM.MOMENTUM, T_moco=cfg.SPM.T_MOCO).cuda()

    # backbone lr x1, bottleneck + classifier lr x10 (constant, as in the SPM code)
    param_group = lambda params, lr: {  # noqa: E731
        "params": params, "lr": lr, "momentum": cfg.OPTIM.MOMENTUM,
        "weight_decay": cfg.OPTIM.WD, "nesterov": cfg.OPTIM.NESTEROV}
    optimizer = torch.optim.SGD([
        param_group(netF.parameters(), cfg.OPTIM.LR),
        param_group(list(netB.parameters()) + list(netC.parameters()), cfg.OPTIM.LR * 10),
    ])

    test_loader = get_test_loader(cfg, txt_test)
    acc, banks, msg = eval_and_build_banks(test_loader, model, cfg)
    logging.info(f"Source-only | {msg}")

    alpha = cfg.SPM.ALPHA_SPM
    train_loader = get_train_loader(cfg, txt_tar, alpha)

    epochs = cfg.TEST.MAX_EPOCH
    if cfg.SPM.MIN_ITERATIONS > epochs * len(train_loader):
        epochs = int(cfg.SPM.MIN_ITERATIONS / len(train_loader))
    alpha_step = (cfg.SPM.ALPHA_SPM - cfg.SPM.ALPHA_SPM_END) / epochs
    logging.info(f"Training for {epochs} epochs ({epochs * len(train_loader)} iterations)")

    for epoch in range(epochs):
        start = time.time()
        train_epoch(train_loader, model, banks, optimizer, epoch, cfg)
        torch.cuda.empty_cache()
        # SPM keeps the kNN banks updated during training; evaluation does not reset them
        acc, _, msg = eval_and_build_banks(test_loader, model, cfg)
        logging.info(f"EPOCH: {epoch + 1}/{epochs} | {msg} | alpha {alpha:.2f} | "
                     f"{time.time() - start:.0f}s")

        if cfg.SPM.CHANGE_ALPHA:
            alpha = max(round(alpha - alpha_step, 2), cfg.SPM.ALPHA_SPM_MIN)
            train_loader = get_train_loader(cfg, txt_tar, alpha)

    logging.info(f"Final accuracy ({cfg.name}): {acc:.2f}%")
    if cfg.ISSAVE:
        torch.save(base_model.state_dict(),
                   osp.join(cfg.output_dir, "target_" + cfg.savename + ".pt"))
    return acc / 100.0
