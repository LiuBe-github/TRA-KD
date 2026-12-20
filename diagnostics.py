#!/usr/bin/env python3
"""Read-only same-batch gradient scale & foreground/background energy audit for SViT KD.

Evaluates task loss, ratio loss, P4 unmasked KD, P5 spatial masks (static, fixed05,
dynamic), and P6 candidate masks (energy-decoupled FG/BG static, token-retention-aware
discrepancy compensation) on the EXACT same model initialization and fixed COCO 1%
batches without mutating weights.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from mmcv.parallel import MMDataParallel
from mmcv.runner import build_optimizer
from mmdet.datasets import build_dataloader, build_dataset
from mmdet.models import build_detector

from train import init_nccl
import detector as base
import losses as p5


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--teacher-config", required=True)
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--coco-root", required=True)
    parser.add_argument(
        "--ann-file",
        required=True,
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batches", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--kd-weight", type=float, default=1.0)
    parser.add_argument("--bg-gamma", type=float, default=0.15)
    parser.add_argument("--ret-beta", type=float, default=2.0)
    return parser.parse_args()


def classify_param_groups(detector):
    groups = {
        "neck": [],
        "adapter_spm_deform": [],
        "vit_blocks": [],
        "selectors": [],
        "heads": [],
    }
    for name, param in detector.named_parameters():
        if not param.requires_grad:
            continue
        if "backbone.selective_modules" in name:
            groups["selectors"].append(param)
        elif name.startswith("neck."):
            groups["neck"].append(param)
        elif any(
            name.startswith(prefix)
            for prefix in (
                "backbone.spm.",
                "backbone.interactions.",
                "backbone.up.",
                "backbone.norm",
                "backbone.level_embed",
            )
        ):
            groups["adapter_spm_deform"].append(param)
        elif name.startswith("backbone."):
            groups["vit_blocks"].append(param)
        else:
            groups["heads"].append(param)
    return groups


def grad_vector(params):
    flats = []
    for p in params:
        if p.grad is not None:
            flats.append(p.grad.detach().float().reshape(-1))
        else:
            flats.append(torch.zeros(p.numel(), device=p.device, dtype=torch.float32))
    if not flats:
        return torch.zeros(1, dtype=torch.float32)
    return torch.cat(flats, dim=0)


def grad_l2(params):
    sq = 0.0
    for p in params:
        if p.grad is not None:
            sq += float(p.grad.detach().float().pow(2).sum().cpu())
    return math.sqrt(sq)


def cosine_sim(v1, v2):
    n1 = float(v1.norm().cpu())
    n2 = float(v2.norm().cpu())
    if n1 <= 1e-12 or n2 <= 1e-12:
        return 0.0
    return float(torch.dot(v1, v2).cpu()) / (n1 * n2)


def energy_decoupled_static_mask(boxes, image_hw, feature_hw, dtype, device, bg_gamma=0.15):
    """FG/BG energy-decoupled inverse-area static mask with exact spatial mean = 1.0."""
    image_h, image_w = image_hw
    fh, fw = feature_hw
    total_cells = float(fh * fw)
    if boxes.numel() == 0:
        return torch.ones((1, 1, fh, fw), dtype=dtype, device=device)

    fg_raw = torch.zeros((1, 1, fh, fw), dtype=dtype, device=device)
    fg_union = torch.zeros((1, 1, fh, fw), dtype=torch.bool, device=device)
    for box in boxes:
        x1 = max(0, min(fw - 1, int(torch.floor(box[0] * fw / image_w).item())))
        y1 = max(0, min(fh - 1, int(torch.floor(box[1] * fh / image_h).item())))
        x2 = max(x1 + 1, min(fw, int(torch.ceil(box[2] * fw / image_w).item())))
        y2 = max(y1 + 1, min(fh, int(torch.ceil(box[3] * fh / image_h).item())))
        area = float(max(1, (x2 - x1) * (y2 - y1)))
        val = torch.as_tensor(1.0 / area, dtype=dtype, device=device)
        fg_raw[:, :, y1:y2, x1:x2] = torch.maximum(fg_raw[:, :, y1:y2, x1:x2], val)
        fg_union[:, :, y1:y2, x1:x2] = True

    fg_sum = float(fg_raw.sum().detach().cpu())
    bg_count = float((~fg_union).sum().detach().cpu())
    if fg_sum <= 0.0 or bg_count <= 0.0:
        return torch.ones((1, 1, fh, fw), dtype=dtype, device=device)

    mask = torch.zeros((1, 1, fh, fw), dtype=dtype, device=device)
    mask = mask + fg_raw * (((1.0 - bg_gamma) * total_cells) / fg_sum)
    bg_val = (bg_gamma * total_cells) / bg_count
    mask[~fg_union] = bg_val
    return mask


def compute_spatial_energy_shares(mask, squared_error, boxes, image_hw, retention_map_level=None):
    """Compute fraction of weighted KD loss falling on FG vs BG, box scales, and pruned tokens."""
    image_h, image_w = image_hw
    _, _, fh, fw = squared_error.shape
    pixel_energy = squared_error.detach().mean(dim=1, keepdim=True) * mask.detach()  # (1,1,fh,fw)
    total_e = float(pixel_energy.sum().cpu())
    if total_e <= 1e-12:
        return {
            "fg_share": 0.0,
            "bg_share": 1.0,
            "small_share": 0.0,
            "med_share": 0.0,
            "large_share": 0.0,
            "pruned_half_share": 0.0,
        }

    fg_mask = torch.zeros((1, 1, fh, fw), dtype=torch.bool, device=squared_error.device)
    small_m = torch.zeros_like(fg_mask)
    med_m = torch.zeros_like(fg_mask)
    large_m = torch.zeros_like(fg_mask)

    for box in boxes:
        bw = float((box[2] - box[0]).clamp_min(0).cpu())
        bh = float((box[3] - box[1]).clamp_min(0).cpu())
        img_area = bw * bh
        x1 = max(0, min(fw - 1, int(torch.floor(box[0] * fw / image_w).item())))
        y1 = max(0, min(fh - 1, int(torch.floor(box[1] * fh / image_h).item())))
        x2 = max(x1 + 1, min(fw, int(torch.ceil(box[2] * fw / image_w).item())))
        y2 = max(y1 + 1, min(fh, int(torch.ceil(box[3] * fh / image_h).item())))
        fg_mask[:, :, y1:y2, x1:x2] = True
        if img_area < 32.0 * 32.0:
            small_m[:, :, y1:y2, x1:x2] = True
        elif img_area < 96.0 * 96.0:
            med_m[:, :, y1:y2, x1:x2] = True
        else:
            large_m[:, :, y1:y2, x1:x2] = True

    pruned_share = 0.0
    if retention_map_level is not None:
        pruned_region = retention_map_level < 0.5
        pruned_share = float(pixel_energy[pruned_region].sum().cpu()) / total_e

    return {
        "fg_share": float(pixel_energy[fg_mask].sum().cpu()) / total_e,
        "bg_share": float(pixel_energy[~fg_mask].sum().cpu()) / total_e,
        "small_share": float(pixel_energy[small_m].sum().cpu()) / total_e,
        "med_share": float(pixel_energy[med_m].sum().cpu()) / total_e,
        "large_share": float(pixel_energy[large_m].sum().cpu()) / total_e,
        "pruned_half_share": pruned_share,
        "mask_bg_mean": (
            float(mask.detach()[~fg_mask].mean().cpu()) if bool((~fg_mask).any()) else 0.0
        ),
        "mask_fg_mean": float(mask.detach()[fg_mask].mean().cpu()) if bool(fg_mask.any()) else 0.0,
    }


def build_variant_kd_loss(
    variant, student_feats, teacher_feats, boxes, image_hw, retention_2d, args
):
    losses = []
    level_shares = []
    eps = 1e-6
    for lvl, (sf, tf) in enumerate(zip(student_feats, teacher_feats)):
        sq = (sf - tf.detach()).pow(2)
        fh, fw = sf.shape[-2:]
        ret_lvl = F.interpolate(retention_2d, size=(fh, fw), mode="bilinear", align_corners=False)

        if variant == "p4_unmasked":
            mask = torch.ones((1, 1, fh, fw), dtype=sf.dtype, device=sf.device)
        elif variant in ("p5_static", "p5_fixed05", "p5_dynamic"):
            rho = {"p5_static": 1.0, "p5_fixed05": 0.5, "p5_dynamic": 0.0}[variant]
            sm = p5.static_proportional_mask(
                boxes, image_hw, (fh, fw), sf.dtype, sf.device, 0.25, 4.0
            )
            dm = p5._normalize_mask(sq.detach().mean(dim=1, keepdim=True), 0.25, 4.0)
            mask = p5._normalize_mask(rho * sm + (1.0 - rho) * dm, 0.25, 4.0)
        elif variant == "p6_decoupled_static":
            mask = energy_decoupled_static_mask(
                boxes, image_hw, (fh, fw), sf.dtype, sf.device, args.bg_gamma
            )
        elif variant == "p6_retention_comp":
            disc = sq.detach().mean(dim=1, keepdim=True)
            disc_norm = disc / disc.mean(dim=(-2, -1), keepdim=True).clamp_min(eps)
            raw = (1.0 + args.ret_beta * (1.0 - ret_lvl)) * disc_norm.clamp(min=0.25, max=6.0)
            mask = raw / raw.mean(dim=(-2, -1), keepdim=True).clamp_min(eps)
        else:
            raise ValueError("unknown variant: {}".format(variant))

        loss_lvl = (sq * mask).mean()
        losses.append(loss_lvl)
        level_shares.append(compute_spatial_energy_shares(mask, sq, boxes, image_hw, ret_lvl))

    agg_shares = {k: float(np.mean([row[k] for row in level_shares])) for k in level_shares[0]}
    return sum(losses) / float(len(losses)), agg_shares, level_shares


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base.set_seed(args.seed)
    torch.cuda.set_device(0)
    if not torch.distributed.is_initialized():
        init_nccl()

    teacher, teacher_info = base.build_teacher(args)
    cfg = base.make_cfg(args)
    dataset = build_dataset(cfg.data.train)
    loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=0,
        num_gpus=1,
        dist=False,
        shuffle=True,
        seed=args.seed,
    )
    detector = build_detector(
        cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg")
    )
    detector.init_weights()
    init_info = base.load_state(detector, args.checkpoint, mode="sparse")
    optimizer = build_optimizer(detector, cfg.optimizer)
    model = MMDataParallel(detector.cuda(), device_ids=[0])
    model.train()

    param_groups = classify_param_groups(model.module)
    param_counts = {k: sum(p.numel() for p in v) for k, v in param_groups.items()}
    tensor_counts = {k: len(v) for k, v in param_groups.items()}

    selector_tensors = []
    sel_handles = []
    for module in model.module.backbone.selective_modules:
        sel_handles.append(
            module.register_forward_hook(
                lambda _m, _in, out: selector_tensors.append(out[0].float())
            )
        )
    student_feat_buf = []
    neck_handle = model.module.neck.register_forward_hook(
        lambda _m, _in, out: student_feat_buf.append(out)
    )

    kd_variants = [
        "p4_unmasked",
        "p5_static",
        "p5_fixed05",
        "p5_dynamic",
        "p6_decoupled_static",
        "p6_retention_comp",
    ]
    probe_records = []
    t0 = time.perf_counter()

    for step, data in enumerate(loader):
        if step >= args.batches:
            break
        boxes = p5.gt_bboxes_from_data(data)
        if boxes.numel() == 0:
            continue
        image_tensor = base.image_tensor_from_data(data)
        with torch.no_grad():
            teacher_feats = base.feature_tensor_list(teacher.extract_feat(image_tensor))

        optimizer.zero_grad()
        selector_tensors.clear()
        student_feat_buf.clear()
        outputs = model.train_step(data, optimizer)
        student_feats = base.feature_tensor_list(student_feat_buf[0])

        # Reconstruct 2D token retention map R(u', v') from the 9 selective blocks (stride 16 = FPN level 2 / P4)
        p4_h, p4_w = student_feats[2].shape[-2:]
        if len(selector_tensors) != 9 or selector_tensors[0].numel() != p4_h * p4_w:
            raise RuntimeError(
                "selector token grid mismatch: count={} numel={} p4_hw=({},{})".format(
                    len(selector_tensors),
                    selector_tensors[0].numel() if selector_tensors else -1,
                    p4_h,
                    p4_w,
                )
            )
        stacked_sel = torch.stack([s.reshape(1, 1, p4_h, p4_w) for s in selector_tensors], dim=0)
        retention_2d = stacked_sel.mean(dim=0).detach()

        total_det_loss = outputs["loss"]
        # Extract ratio_loss tensor from detector forward by recomputing ratio_loss or total_det_loss breakdown
        # Note: outputs['log_vars'] has scalar backbone.ratio_loss; total_det_loss includes both task det & ratio_loss.
        optimizer.zero_grad()
        total_det_loss.backward(retain_graph=True)
        det_norms = {g: grad_l2(ps) for g, ps in param_groups.items()}
        det_neck_vec = grad_vector(param_groups["neck"])
        det_adap_vec = grad_vector(param_groups["adapter_spm_deform"])

        batch_row = {
            "batch_index": step,
            "num_gt_boxes": int(boxes.shape[0]),
            "mean_token_retention": float(retention_2d.mean().cpu()),
            "loss_det_plus_ratio": base.scalar(total_det_loss),
            "ratio_loss_logged": float(outputs["log_vars"].get("backbone.ratio_loss", 0.0)),
            "det_plus_ratio_grad_norms": det_norms,
            "variants": {},
        }

        for v_idx, variant in enumerate(kd_variants):
            optimizer.zero_grad()
            kd_loss, agg_shares, _ = build_variant_kd_loss(
                variant,
                student_feats,
                teacher_feats,
                boxes,
                image_tensor.shape[-2:],
                retention_2d,
                args,
            )
            (args.kd_weight * kd_loss).backward(retain_graph=(v_idx < len(kd_variants) - 1))
            v_norms = {g: grad_l2(ps) for g, ps in param_groups.items()}
            v_neck_vec = grad_vector(param_groups["neck"])
            v_adap_vec = grad_vector(param_groups["adapter_spm_deform"])
            batch_row["variants"][variant] = {
                "kd_loss": base.scalar(kd_loss),
                "grad_norms": v_norms,
                "cos_with_det_neck": cosine_sim(det_neck_vec, v_neck_vec),
                "cos_with_det_adapter": cosine_sim(det_adap_vec, v_adap_vec),
                "energy_shares": agg_shares,
            }

        optimizer.zero_grad()
        probe_records.append(batch_row)
        if (len(probe_records)) % 6 == 0:
            print("[grad-audit] processed {} valid batches".format(len(probe_records)), flush=True)

    for h in sel_handles:
        h.remove()
    neck_handle.remove()

    # Aggregate statistics across batches
    summary_variants = {}
    for variant in kd_variants:
        rows = [b["variants"][variant] for b in probe_records]
        summary_variants[variant] = {
            "mean_kd_loss": float(np.mean([r["kd_loss"] for r in rows])),
            "mean_grad_norms": {
                g: float(np.mean([r["grad_norms"][g] for r in rows])) for g in param_groups
            },
            "kd_to_det_grad_ratio": {
                g: float(
                    np.mean([r["grad_norms"][g] for r in rows])
                    / max(
                        1e-12, np.mean([b["det_plus_ratio_grad_norms"][g] for b in probe_records])
                    )
                )
                for g in param_groups
            },
            "mean_cos_with_det_neck": float(np.mean([r["cos_with_det_neck"] for r in rows])),
            "mean_cos_with_det_adapter": float(np.mean([r["cos_with_det_adapter"] for r in rows])),
            "mean_energy_shares": {
                k: float(np.mean([r["energy_shares"][k] for r in rows]))
                for k in rows[0]["energy_shares"]
            },
        }

    det_summary_norms = {
        g: float(np.mean([b["det_plus_ratio_grad_norms"][g] for b in probe_records]))
        for g in param_groups
    }

    payload = {
        "status": "PASS",
        "schema": "hscd-svit-gradient-scale-audit-v1",
        "seed": args.seed,
        "valid_batches": len(probe_records),
        "elapsed_sec": time.perf_counter() - t0,
        "annotation_sha256": base.sha256(args.ann_file),
        "teacher_checkpoint_sha256": teacher_info["checkpoint_sha256"],
        "student_init_sha256": init_info["checkpoint_sha256"],
        "param_group_tensor_counts": tensor_counts,
        "param_group_element_counts": param_counts,
        "det_plus_ratio_mean_grad_norms": det_summary_norms,
        "variants_summary": summary_variants,
        "per_batch": probe_records,
    }
    out_json = out_dir / "gradient_audit_summary.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("GRADIENT_AUDIT_PASS batches={} out={}".format(len(probe_records), out_json), flush=True)


if __name__ == "__main__":
    main()
