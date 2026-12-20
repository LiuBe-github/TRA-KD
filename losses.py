"""Batch-one pyramid distillation and selector supervision. Requires only NumPy and PyTorch."""

import numpy as np
import torch
import torch.nn.functional as F


def feature_tensor_list(value):
    if isinstance(value, dict):
        value = list(value.values())
    if not isinstance(value, (tuple, list)):
        raise RuntimeError("feature output is not a tuple/list: {}".format(type(value)))
    tensors = [item for item in value if torch.is_tensor(item)]
    if not tensors:
        raise RuntimeError("feature output contains no tensors")
    return tensors


def _unwrap(value):
    if hasattr(value, "data") and not torch.is_tensor(value):
        value = value.data
    return value


def _find_bbox_tensor(value):
    value = _unwrap(value)
    if torch.is_tensor(value):
        if value.ndim == 2 and value.shape[-1] == 4:
            return value
        return None
    if isinstance(value, (list, tuple)):
        for item in value:
            found = _find_bbox_tensor(item)
            if found is not None:
                return found
    return None


def gt_bboxes_from_data(data):
    if "gt_bboxes" not in data:
        raise RuntimeError("training batch has no gt_bboxes")
    boxes = _find_bbox_tensor(data["gt_bboxes"])
    if boxes is None:
        raise RuntimeError("could not extract Nx4 tensor from gt_bboxes")
    return boxes.cuda().float()


def _normalize_mask(mask, mask_min, mask_max):
    eps = torch.finfo(mask.dtype).eps
    mask = mask / mask.mean(dim=(-2, -1), keepdim=True).clamp_min(eps)
    mask = mask.clamp(min=mask_min, max=mask_max)
    return mask / mask.mean(dim=(-2, -1), keepdim=True).clamp_min(eps)


def static_proportional_mask(boxes, image_hw, feature_hw, dtype, device, mask_min, mask_max):
    image_h, image_w = image_hw
    feature_h, feature_w = feature_hw
    background_weight = 1.0 / float(max(1, feature_h * feature_w))
    mask = torch.full((1, 1, feature_h, feature_w), background_weight, dtype=dtype, device=device)
    for box in boxes:
        x1 = max(0, min(feature_w - 1, int(torch.floor(box[0] * feature_w / image_w).item())))
        y1 = max(0, min(feature_h - 1, int(torch.floor(box[1] * feature_h / image_h).item())))
        x2 = max(x1 + 1, min(feature_w, int(torch.ceil(box[2] * feature_w / image_w).item())))
        y2 = max(y1 + 1, min(feature_h, int(torch.ceil(box[3] * feature_h / image_h).item())))
        area = max(1, (x2 - x1) * (y2 - y1))
        object_weight = torch.as_tensor(1.0 / float(area), dtype=dtype, device=device)
        region = mask[:, :, y1:y2, x1:x2]
        mask[:, :, y1:y2, x1:x2] = torch.maximum(region, object_weight)
    return _normalize_mask(mask, mask_min, mask_max)


def masked_feature_kd_loss(
    student_features, teacher_features, boxes, image_hw, rho, mask_min, mask_max
):
    student = feature_tensor_list(student_features)
    teacher = feature_tensor_list(teacher_features)
    if len(student) != len(teacher):
        raise RuntimeError("feature level count mismatch")
    losses = []
    stats = []
    for level, (student_feature, teacher_feature) in enumerate(zip(student, teacher)):
        if student_feature.shape != teacher_feature.shape:
            raise RuntimeError("feature shape mismatch at level {}".format(level))
        if student_feature.shape[0] != 1:
            raise RuntimeError("masked KD requires batch size 1")
        squared_error = (student_feature - teacher_feature.detach()).pow(2)
        static_mask = static_proportional_mask(
            boxes,
            image_hw,
            student_feature.shape[-2:],
            student_feature.dtype,
            student_feature.device,
            mask_min,
            mask_max,
        )
        dynamic_mask = _normalize_mask(
            squared_error.detach().mean(dim=1, keepdim=True), mask_min, mask_max
        )
        effective_mask = _normalize_mask(
            rho * static_mask + (1.0 - rho) * dynamic_mask, mask_min, mask_max
        )
        loss = (squared_error * effective_mask).mean()
        if not torch.isfinite(loss) or float(loss.detach().cpu()) <= 0:
            raise RuntimeError("invalid masked KD loss at level {}".format(level))
        losses.append(loss)
        stats.append(
            {
                "level": level,
                "shape": list(student_feature.shape),
                "static_min": float(static_mask.min().detach().cpu()),
                "static_max": float(static_mask.max().detach().cpu()),
                "static_mean": float(static_mask.mean().detach().cpu()),
                "dynamic_min": float(dynamic_mask.min().detach().cpu()),
                "dynamic_max": float(dynamic_mask.max().detach().cpu()),
                "dynamic_mean": float(dynamic_mask.mean().detach().cpu()),
                "effective_min": float(effective_mask.min().detach().cpu()),
                "effective_max": float(effective_mask.max().detach().cpu()),
                "effective_mean": float(effective_mask.mean().detach().cpu()),
                "loss": float(loss.detach().cpu()),
            }
        )
    return sum(losses) / float(len(losses)), stats


def pkd_standardize(feat, eps=1e-6):
    """Per-channel spatial zero-mean unit-variance standardization (PKD, NeurIPS'22)."""
    mean = feat.mean(dim=(-2, -1), keepdim=True)
    std = feat.std(dim=(-2, -1), keepdim=True, unbiased=False)
    return (feat - mean) / (std + eps)


def build_box_inverse_area_map(boxes, image_hw, feature_hw, dtype, device):
    """Return (fg_weights, fg_mask) where fg_weights(u,v) = max_{m ni (u,v)} 1 / Area_k(m)."""
    image_h, image_w = image_hw
    fh, fw = feature_hw
    fg_weights = torch.zeros((1, 1, fh, fw), dtype=dtype, device=device)
    fg_mask = torch.zeros((1, 1, fh, fw), dtype=torch.bool, device=device)
    for box in boxes:
        x1 = max(0, min(fw - 1, int(torch.floor(box[0] * fw / image_w).item())))
        y1 = max(0, min(fh - 1, int(torch.floor(box[1] * fh / image_h).item())))
        x2 = max(x1 + 1, min(fw, int(torch.ceil(box[2] * fw / image_w).item())))
        y2 = max(y1 + 1, min(fh, int(torch.ceil(box[3] * fh / image_h).item())))
        area = float(max(1, (x2 - x1) * (y2 - y1)))
        val = torch.as_tensor(1.0 / area, dtype=dtype, device=device)
        fg_weights[:, :, y1:y2, x1:x2] = torch.maximum(fg_weights[:, :, y1:y2, x1:x2], val)
        fg_mask[:, :, y1:y2, x1:x2] = True
    return fg_weights, fg_mask


def fgd_attention_maps(teacher_feat, temp=0.5):
    """FGD (CVPR'22) spatial and channel attention masks from frozen teacher feature."""
    _, c, h, w = teacher_feat.shape
    t_abs = teacher_feat.detach().abs()
    # Spatial attention: H*W * softmax(mean_c(|T|) / temp)
    s_energy = t_abs.mean(dim=1, keepdim=True).reshape(1, -1)
    s_attn = float(h * w) * F.softmax(s_energy / temp, dim=-1)
    s_attn = s_attn.reshape(1, 1, h, w)
    # Channel attention: C * softmax(mean_{h,w}(|T|) / temp)
    c_energy = t_abs.mean(dim=(-2, -1), keepdim=False)
    c_attn = float(c) * F.softmax(c_energy / temp, dim=-1)
    c_attn = c_attn.reshape(1, c, 1, 1)
    return s_attn, c_attn


def solve_budget_matched_probs(saliency_2d, target_ratio, temp=0.7):
    """Map spatial saliency z in R^{1x1xHxW} to q = sigmoid((z_norm + b)/temp) with mean(q) approximately target_ratio."""
    with torch.no_grad():
        z = saliency_2d.detach().float()
        z = (z - z.mean()) / (z.std(unbiased=False) + 1e-6)
        lo, hi = -12.0, 12.0
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            m = float(torch.sigmoid((z + mid) / temp).mean().cpu())
            if m < target_ratio:
                lo = mid
            else:
                hi = mid
        b = 0.5 * (lo + hi)
        q = torch.sigmoid((z + b) / temp).clamp(1e-4, 1.0 - 1e-4)
    return q


def compute_selector_kl_loss(gate_log_probs, teacher_p4, boxes, image_hw, keep_ratios):
    """Budget-preserving binary KL alignment between teacher+GT saliency and L4..L12 selector gates."""
    _, _, h16, w16 = teacher_p4.shape
    t_sal = teacher_p4.detach().pow(2).mean(dim=1, keepdim=True).sqrt()
    t_sal = t_sal / (t_sal.mean() + 1e-6)
    fg_w, fg_m = build_box_inverse_area_map(boxes, image_hw, (h16, w16), t_sal.dtype, t_sal.device)
    if bool(fg_m.any()):
        # Give foreground tokens (especially small boxes via sqrt inverse-area boost) priority in saliency
        fg_boost = fg_w.sqrt()
        fg_boost = fg_boost / (fg_boost[fg_m].mean() + 1e-6)
        joint_saliency = t_sal + 0.75 * fg_boost
    else:
        joint_saliency = t_sal

    kl_losses = []
    mean_q_list = []
    mean_p_list = []
    for idx, log_prob in enumerate(gate_log_probs):
        # log_prob has shape (1, L, 2) from SelectiveModule.gate2 (LogSoftmax(dim=-1))
        # index 0 = keep, index 1 = drop (see selective_vit.py line 65)
        target_r = float(keep_ratios[idx])
        q = solve_budget_matched_probs(joint_saliency, target_r).reshape(1, -1)  # (1, L)
        log_p_keep = log_prob[:, :, 0]
        log_p_drop = log_prob[:, :, 1]
        kl = q * (torch.log(q) - log_p_keep) + (1.0 - q) * (torch.log(1.0 - q) - log_p_drop)
        kl_losses.append(kl.mean())
        mean_q_list.append(float(q.mean().detach().cpu()))
        mean_p_list.append(float(log_p_keep.detach().exp().mean().cpu()))

    return sum(kl_losses) / float(len(kl_losses)), {
        "target_mean": float(np.mean(keep_ratios)),
        "q_mean": float(np.mean(mean_q_list)),
        "p_keep_prob_mean": float(np.mean(mean_p_list)),
    }


def feature_loss(method, student_feats, teacher_feats, boxes, image_hw, retention_2d, args):
    student = feature_tensor_list(student_feats)
    teacher = feature_tensor_list(teacher_feats)
    if len(student) != len(teacher):
        raise RuntimeError("FPN level count mismatch")

    if any(s.shape != t.shape or s.ndim != 4 or s.shape[0] != 1 for s, t in zip(student, teacher)):
        raise ValueError("Expected matching [1,C,H,W] feature pairs")
    retention_2d = retention_2d.detach()
    level_losses = []
    level_stats = []
    eps = 1e-6

    for lvl, (sf, tf) in enumerate(zip(student, teacher)):
        fh, fw = sf.shape[-2:]
        tf_det = tf.detach()

        if method == "pkd":
            s_norm = pkd_standardize(sf)
            t_norm = pkd_standardize(tf_det)
            loss_lvl = 0.5 * F.mse_loss(s_norm, t_norm)
            level_stats.append({"level": lvl, "loss": float(loss_lvl.detach().cpu())})
            level_losses.append(loss_lvl)

        elif method == "fgd":
            # FGD spatial+channel attention with convex inverse-area FG / BG decoupling
            s_norm = pkd_standardize(sf)
            t_norm = pkd_standardize(tf_det)
            s_attn, c_attn = fgd_attention_maps(tf_det, temp=args.fgd_temp)
            diff_sq = 0.5 * (s_norm - t_norm).pow(2) * c_attn  # (1, C, H, W)
            spatial_err = diff_sq.mean(dim=1, keepdim=True) * s_attn  # (1, 1, H, W)

            fg_w, fg_m = build_box_inverse_area_map(boxes, image_hw, (fh, fw), sf.dtype, sf.device)
            bg_m = ~fg_m
            if bool(fg_m.any()) and bool(bg_m.any()):
                fg_loss = (spatial_err * fg_w).sum() / fg_w.sum().clamp_min(eps)
                bg_w = bg_m.to(sf.dtype)
                bg_loss = (spatial_err * bg_w).sum() / bg_w.sum().clamp_min(eps)
                loss_lvl = args.fg_alpha * fg_loss + (1.0 - args.fg_alpha) * bg_loss
            else:
                loss_lvl = spatial_err.mean()
            level_stats.append({"level": lvl, "loss": float(loss_lvl.detach().cpu())})
            level_losses.append(loss_lvl)

        elif method in ("tra_mask_only", "tra_full"):
            # Standardized Pearson discrepancy + Token-Retention-Aware Scale-Decoupled Compensation
            s_norm = pkd_standardize(sf)
            t_norm = pkd_standardize(tf_det)
            pixel_err = 0.5 * (s_norm - t_norm).pow(2).mean(dim=1, keepdim=True)  # (1, 1, H, W)

            ret_lvl = F.interpolate(
                retention_2d, size=(fh, fw), mode="bilinear", align_corners=False
            )
            drop_lvl = (1.0 - ret_lvl).clamp(0.0, 1.0)
            if getattr(args, "control", "none") == "shuffle":
                _, region = build_box_inverse_area_map(
                    boxes, image_hw, (fh, fw), sf.dtype, sf.device
                )
                drop_lvl = permute_regions(drop_lvl, region, args.shuffle_rng)
            # Pruned-token compensation factor: 1 + beta * D_k(u,v)
            ret_comp = 1.0 + args.ret_beta * drop_lvl
            # Mild teacher saliency modulation so blank background sky isn't over-amplified
            t_sal = tf_det.abs().mean(dim=1, keepdim=True)
            t_sal = (t_sal / t_sal.mean().clamp_min(eps)).clamp(0.5, 2.5)
            mod_weight = ret_comp * t_sal

            fg_w, fg_m = build_box_inverse_area_map(boxes, image_hw, (fh, fw), sf.dtype, sf.device)
            bg_m = ~fg_m
            if bool(fg_m.any()) and bool(bg_m.any()):
                fg_eff = fg_w * mod_weight
                bg_eff = bg_m.to(sf.dtype) * mod_weight
                fg_loss = (pixel_err * fg_eff).sum() / fg_eff.sum().clamp_min(eps)
                bg_loss = (pixel_err * bg_eff).sum() / bg_eff.sum().clamp_min(eps)
                loss_lvl = args.fg_alpha * fg_loss + (1.0 - args.fg_alpha) * bg_loss
            else:
                norm_mod = mod_weight / mod_weight.mean().clamp_min(eps)
                loss_lvl = (pixel_err * norm_mod).mean()

            level_stats.append(
                {
                    "level": lvl,
                    "loss": float(loss_lvl.detach().cpu()),
                    "mean_drop_rate": float(drop_lvl.mean().detach().cpu()),
                    "mean_ret_comp": float(ret_comp.mean().detach().cpu()),
                }
            )
            level_losses.append(loss_lvl)
        else:
            raise ValueError("Unsupported method: {}".format(method))

    return sum(level_losses) / float(len(level_losses)), level_stats


def retention_map(masks, hw, use_last=False):
    """Convert nine sampled gates to a detached spatial map."""
    if len(masks) != 9 or any(m.numel() != hw[0] * hw[1] for m in masks):
        raise ValueError("Expected nine patch masks matching the P4 grid")
    return torch.stack(
        [m.detach().float().reshape(1, 1, *hw) for m in (masks[-1:] if use_last else masks)]
    ).mean(0)


def permute_regions(drop, fg, generator):
    """Keep each region's marginal distribution. Use a separate CPU RNG."""
    values = drop.clone()
    for region in (fg, ~fg):
        flat = drop[region]
        order = torch.randperm(flat.numel(), generator=generator, device="cpu")
        values[region] = flat[order.to(flat.device)]
    return values
