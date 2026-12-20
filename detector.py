"""SViT model construction, initialization and optimization helpers."""

import hashlib
import os
import random
import re
from losses import feature_tensor_list
from collections import OrderedDict

import mmcv_custom  # noqa: F401
import mmdet_custom  # noqa: F401

_REGISTRIES = (mmcv_custom, mmdet_custom)
import numpy as np
import torch
import torch.nn.functional as F
from mmcv import Config
from mmdet.models import build_detector

from change_key_name import revise_keys


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scalar(value):
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu())
    return float(value)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def revise_dense_state(state_dict):
    revised = OrderedDict()
    for old_key, value in state_dict.items():
        key = re.sub(r"^module\.", "", old_key)
        for pattern, replacement in revise_keys:
            key = re.sub(pattern, replacement, key)
        revised[key] = value
    return revised


def load_state(model, checkpoint_path, mode):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("state_dict", checkpoint)
    if mode == "sparse":
        state = revise_dense_state(state)
    incompatible = model.load_state_dict(state, strict=(mode == "dense"))
    if mode == "sparse" and (
        len(incompatible.missing_keys) != 54
        or incompatible.unexpected_keys
        or any(not k.startswith("backbone.selective_modules.") for k in incompatible.missing_keys)
    ):
        raise RuntimeError("Only the 54 new selector parameters may be missing")
    return {
        "checkpoint_sha256": sha256(checkpoint_path),
        "missing_count": len(incompatible.missing_keys),
        "unexpected_count": len(incompatible.unexpected_keys),
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
    }


def make_cfg(args):
    cfg = Config.fromfile(args.config)
    cfg.fp16 = None
    cfg.data.samples_per_gpu = 1
    cfg.data.workers_per_gpu = 0
    cfg.data.train.ann_file = args.ann_file
    cfg.data.train.img_prefix = os.path.join(args.coco_root, "train2017/")
    cfg.optimizer.lr = float(cfg.optimizer.lr)
    cfg.seed = args.seed
    if cfg.model.get("pretrained") is not None:
        cfg.model.pretrained = None
    if cfg.model.get("backbone") is not None and cfg.model.backbone.get("pretrained") is not None:
        cfg.model.backbone.pretrained = None
    return cfg


def build_teacher(args):
    cfg = Config.fromfile(args.teacher_config)
    cfg.fp16 = None
    if cfg.model.get("pretrained") is not None:
        cfg.model.pretrained = None
    if cfg.model.get("backbone") is not None and cfg.model.backbone.get("pretrained") is not None:
        cfg.model.backbone.pretrained = None
    cfg.model.train_cfg = None
    teacher = build_detector(cfg.model, train_cfg=None, test_cfg=cfg.get("test_cfg"))
    teacher.init_weights()
    info = load_state(teacher, args.teacher_checkpoint, mode="dense")
    teacher.cuda().eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    return teacher, info


def image_tensor_from_data(data):
    value = data["img"]
    if hasattr(value, "data"):
        value = value.data
    if isinstance(value, (list, tuple)):
        value = value[0]
    if hasattr(value, "data") and not torch.is_tensor(value):
        value = value.data
    if isinstance(value, (list, tuple)):
        value = value[0]
    if not torch.is_tensor(value):
        raise RuntimeError(
            "could not extract image tensor from data['img']: {}".format(type(value))
        )
    tensor = value.cuda()
    if tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)
    return tensor


def feature_kd_loss(student_features, teacher_features):
    student = feature_tensor_list(student_features)
    teacher = feature_tensor_list(teacher_features)
    if len(student) != len(teacher):
        raise RuntimeError(
            "feature level count mismatch: student={} teacher={}".format(len(student), len(teacher))
        )
    losses = []
    shapes = []
    for index, (student_feature, teacher_feature) in enumerate(zip(student, teacher)):
        if student_feature.shape != teacher_feature.shape:
            raise RuntimeError(
                "feature shape mismatch at level {}: student={} teacher={}".format(
                    index, tuple(student_feature.shape), tuple(teacher_feature.shape)
                )
            )
        losses.append(F.mse_loss(student_feature, teacher_feature.detach()))
        shapes.append(list(student_feature.shape))
    return sum(losses) / float(len(losses)), shapes


def set_lr(optimizer, base_lr, lr_config, iteration, epoch_length, epoch):
    warmup_iters = int(lr_config.get("warmup_iters", 0) or 0)
    warmup_ratio = float(lr_config.get("warmup_ratio", 0.001) or 0.001)
    if warmup_iters > 0 and iteration <= warmup_iters:
        ratio = warmup_ratio + (1.0 - warmup_ratio) * float(iteration) / float(warmup_iters)
        lr = base_lr * ratio
    else:
        policy = lr_config.get("policy", "step")
        if policy == "step":
            milestones = lr_config.get("step", []) or []
            decay = sum(1 for milestone in milestones if epoch >= int(milestone))
            lr = base_lr * (0.1**decay)
        elif policy == "CosineAnnealing":
            total_epochs = int(lr_config.get("total_epochs", 12))
            progress = min(1.0, float(epoch) / float(max(1, total_epochs)))
            lr = base_lr * 0.5 * (1.0 + np.cos(np.pi * progress))
        else:
            lr = base_lr
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr
