#!/usr/bin/env python3
"""Single-GPU SViT conversion. A zero KD weight is logged as an effective NoKD run."""

import argparse
import errno
import gc
import json
import math
import random
import time
from collections import deque
from pathlib import Path

import torch
from mmcv.parallel import MMDataParallel
from mmcv.runner import build_optimizer
from mmdet.datasets import build_dataloader, build_dataset
from mmdet.models import build_detector

import detector as base
import losses
from losses import feature_loss, compute_selector_kl_loss
from verify import METHODS


def validate_ratios(values):
    ratios = [float(x) for x in values]
    if len(ratios) != 9 or not all(0 < x <= 1 for x in ratios):
        raise ValueError("expected nine keep ratios in (0, 1]")
    return ratios


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--teacher-config")
    parser.add_argument("--teacher-checkpoint")
    parser.add_argument("--coco-root", required=True)
    parser.add_argument("--ann-file", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--dataset-tag", default="coco_1pct")
    parser.add_argument("--sparsity-tag", default="0.50x")
    parser.add_argument("--keep-ratios", help="Nine comma-separated selector targets in (0, 1].")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--max-iters", type=int, default=0, help="Positive for smoke tests only.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--kd-weight", type=float, default=2.0)
    parser.add_argument("--fg-alpha", type=float, default=0.6)
    parser.add_argument("--ret-beta", type=float, default=1.5)
    parser.add_argument("--sel-weight", type=float, default=0.08)
    parser.add_argument("--fgd-temp", type=float, default=0.5)
    parser.add_argument("--lr-steps", help="Comma-separated epoch milestones, defaults to config.")
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--control", choices=["none", "shuffle", "last"], default="none")
    args = parser.parse_args()
    if args.control != "none" and (args.method != "tra_mask_only" or args.kd_weight == 0):
        parser.error("controls require TRA-Mask")
    if not (
        0 <= args.fg_alpha <= 1
        and 0 <= args.ret_beta < math.inf
        and 0 <= args.sel_weight < math.inf
        and 0 < args.fgd_temp < math.inf
    ):
        parser.error("invalid loss parameters")
    if args.control == "shuffle":
        args.shuffle_rng = torch.Generator().manual_seed(args.seed % 2**32)

    if args.seed < 0 or args.epochs < 1 or args.max_iters < 0 or args.log_interval < 1:
        parser.error("seed/max-iters must be nonnegative and epochs/log-interval positive")
    if not math.isfinite(args.kd_weight) or args.kd_weight < 0:
        parser.error("kd-weight must be finite and nonnegative")
    try:
        if args.keep_ratios is not None:
            args.keep_ratios = validate_ratios(args.keep_ratios.split(","))
        if args.lr_steps is not None:
            args.lr_steps = [int(x) for x in args.lr_steps.split(",")]
    except ValueError as exc:
        parser.error(str(exc))
    args.requested_method = args.method
    if args.method == "nokd" or args.kd_weight == 0:
        args.method = "nokd"
        args.kd_weight = 0.0
    elif not (args.teacher_config and args.teacher_checkpoint):
        parser.error("KD requires --teacher-config and --teacher-checkpoint")
    if args.method != "tra_full":
        args.sel_weight = 0.0
    return args


def init_nccl():
    # TCPStore owns the listening socket through rendezvous. A probe followed
    # by closing the socket would let another worker race us for the port.
    ports = list(range(29500, 29991))
    random.SystemRandom().shuffle(ports)
    for port in ports:
        try:
            store = torch.distributed.TCPStore("127.0.0.1", port, 1, True)
        except (RuntimeError, OSError) as exc:
            message = str(exc).lower()
            if (
                getattr(exc, "errno", None) == errno.EADDRINUSE
                or "address already in use" in message
                or "eaddrinuse" in message
            ):
                continue
            raise
        torch.distributed.init_process_group(backend="nccl", store=store, rank=0, world_size=1)
        return
    raise RuntimeError("no free NCCL port in [29500, 29990]")


def teacher_checksum(teacher):
    return float(sum(p.detach().double().sum().cpu() for p in teacher.parameters()))


def main():
    args = parse_args()
    cfg = base.make_cfg(args)
    if args.keep_ratios is not None:
        cfg.model.backbone.keep_ratio = args.keep_ratios
    keep_ratios = validate_ratios(cfg.model.backbone.keep_ratio)
    if args.lr_steps is not None:
        cfg.lr_config["step"] = args.lr_steps

    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=False)
    # P4 calls numpy.random.seed, whose scalar input is a uint32.
    rng_seed = args.seed if args.seed < 2**32 else random.Random(args.seed).getrandbits(32)
    base.set_seed(rng_seed)
    torch.cuda.set_device(0)
    if not torch.distributed.is_initialized():
        init_nccl()
    torch.cuda.reset_peak_memory_stats()

    teacher = None
    teacher_payload = None
    if args.method != "nokd":
        teacher, teacher_info = base.build_teacher(args)
        teacher_payload = {
            "checkpoint_sha256": teacher_info["checkpoint_sha256"],
            "requires_grad": any(p.requires_grad for p in teacher.parameters()),
            "parameter_checksum_before": teacher_checksum(teacher),
        }

    metadata = {
        "mode": "v2_" + args.method,
        "method": args.method,
        "requested_method": args.requested_method,
        "seed": args.seed,
        "rng_seed": rng_seed,
        "epochs": args.epochs,
        "dataset_tag": args.dataset_tag,
        "sparsity_tag": args.sparsity_tag,
        "effective_keep_ratios": keep_ratios,
        "kd_weight": args.kd_weight,
        "fg_alpha": args.fg_alpha,
        "ret_beta": args.ret_beta,
        "control": args.control,
        "sel_weight": args.sel_weight,
        "fgd_temp": args.fgd_temp,
        "lr_step": cfg.lr_config.get("step"),
    }
    dataset = build_dataset(cfg.data.train)
    loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=0,
        num_gpus=1,
        dist=False,
        shuffle=True,
        seed=rng_seed,
    )
    epoch_length = len(loader)
    if not epoch_length or args.max_iters > args.epochs * epoch_length:
        raise ValueError("insufficient training batches for the requested run")
    model = build_detector(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
    model.init_weights()
    init_info = base.load_state(model, args.checkpoint, mode="sparse")
    optimizer = build_optimizer(model, cfg.optimizer)
    base_lr = float(cfg.optimizer.lr)
    model = MMDataParallel(model.cuda(), device_ids=[0])
    model.train()

    # Bound host memory for long COCO runs. Preserve all nine records per
    # logged iteration (every iteration in smoke) and the final ten steps.
    token_records = deque(maxlen=90)
    token_count = 0
    selector_tensors = []
    gate_log_probs = []
    student_features_buffer = []
    handles = []
    selectors = model.module.backbone.selective_modules
    if len(selectors) != 9:
        raise RuntimeError("expected 9 selector modules")
    for idx, module in enumerate(selectors):

        def record_selector(_module, _inputs, output, index=idx):
            nonlocal token_count
            sel, diff_sel = output
            hard = sel.detach().float()
            selector_tensors.append(hard)
            token_count += 1
            token_records.append(
                {
                    "selector_index": index,
                    "hard_keep_ratio": float(hard.mean().cpu()),
                    "diff_keep_ratio": float(diff_sel.detach().float().mean().cpu()),
                    "tokens": int(hard.numel()),
                }
            )

        handles.append(module.register_forward_hook(record_selector))
        if args.method == "tra_full" and args.sel_weight > 0:
            handles.append(
                module.gate2.register_forward_hook(lambda _m, _in, out: gate_log_probs.append(out))
            )
    if teacher is not None:
        handles.append(
            model.module.neck.register_forward_hook(
                lambda _m, _in, out: student_features_buffer.append(out)
            )
        )

    grad_clip = (cfg.get("optimizer_config") or {}).get("grad_clip") or {}
    max_norm = float(grad_clip.get("max_norm") or 0)
    history = []
    wall_start = time.perf_counter()
    iteration = 0
    stop_early = False
    latest = work_dir / "latest.pth"
    for epoch in range(args.epochs):
        for step, data in enumerate(loader):
            iteration += 1
            current_lr = base.set_lr(
                optimizer, base_lr, cfg.lr_config, iteration, epoch_length, epoch
            )
            if teacher is not None:
                image_tensor = base.image_tensor_from_data(data)
                boxes = losses.gt_bboxes_from_data(data)
                with torch.no_grad():
                    teacher_features = base.feature_tensor_list(teacher.extract_feat(image_tensor))

            optimizer.zero_grad()
            student_features_buffer.clear()
            selector_tensors.clear()
            gate_log_probs.clear()
            torch.cuda.synchronize()
            start = time.perf_counter()

            outputs = model.train_step(data, optimizer)
            if len(selector_tensors) != 9:
                raise RuntimeError("expected 9 selector outputs")
            # GumbelTwoStageDetector already includes the weighted ratio loss.
            detection_loss = outputs["loss"]
            total_loss = detection_loss
            kd_loss = 0.0
            sel_kl_loss = 0.0
            kd_stats = sel_stats = None
            if teacher is not None:
                if len(student_features_buffer) != 1:
                    raise RuntimeError("expected one student neck output")
                student_features = base.feature_tensor_list(student_features_buffer[0])
                h, w = student_features[2].shape[-2:]
                retention_2d = losses.retention_map(
                    selector_tensors, (h, w), args.control == "last"
                )
                if args.method == "raw":
                    kd_loss, kd_stats = base.feature_kd_loss(student_features, teacher_features)
                elif args.method in ("static", "dynamic", "fixed", "annealed"):
                    rho = {
                        "static": 1.0,
                        "dynamic": 0.0,
                        "fixed": 0.5,
                        "annealed": 1.0 - epoch / max(1, args.epochs - 1),
                    }[args.method]
                    kd_loss, kd_stats = losses.masked_feature_kd_loss(
                        student_features,
                        teacher_features,
                        boxes,
                        image_tensor.shape[-2:],
                        rho,
                        0.25,
                        4.0,
                    )
                else:
                    kd_loss, kd_stats = feature_loss(
                        args.method,
                        student_features,
                        teacher_features,
                        boxes,
                        image_tensor.shape[-2:],
                        retention_2d,
                        args,
                    )
                if args.method == "tra_full" and args.sel_weight > 0:
                    if len(gate_log_probs) != 9:
                        raise RuntimeError("expected 9 gate2 outputs")
                    sel_kl_loss, sel_stats = compute_selector_kl_loss(
                        gate_log_probs,
                        teacher_features[2],
                        boxes,
                        image_tensor.shape[-2:],
                        keep_ratios,
                    )
                total_loss = (
                    detection_loss + args.kd_weight * kd_loss + args.sel_weight * sel_kl_loss
                )

            if not torch.isfinite(total_loss):
                raise RuntimeError("non-finite loss at iteration {}".format(iteration))
            total_loss.backward()
            if max_norm:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            if teacher is not None and any(p.grad is not None for p in teacher.parameters()):
                raise RuntimeError("frozen teacher received gradients")
            if args.max_iters > 0:
                selector_grad_count = sum(p.grad is not None for p in selectors.parameters())
                if selector_grad_count != 54:
                    raise RuntimeError(
                        "expected 54 selector gradients, got {}".format(selector_grad_count)
                    )
                if not all(
                    torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
                ):
                    raise RuntimeError("non-finite student gradients in smoke test")

            optimizer.step()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if iteration % args.log_interval == 0 or step == 0 or args.max_iters > 0:
                records = list(token_records)[-9:]
                row = {
                    "epoch": epoch + 1,
                    "iteration": iteration,
                    "step_in_epoch": step + 1,
                    "method": args.method,
                    "lr": current_lr,
                    "elapsed_sec": elapsed,
                    "loss_detection": base.scalar(detection_loss),
                    "loss_kd": base.scalar(kd_loss),
                    "loss_kd_weighted": args.kd_weight * base.scalar(kd_loss),
                    "loss_sel_kl": base.scalar(sel_kl_loss),
                    "loss_total": base.scalar(total_loss),
                    "mean_retention": sum(t["hard_keep_ratio"] for t in records) / 9,
                    "selector_token_records": records,
                    "kd_stats": kd_stats,
                    "sel_stats": sel_stats,
                    "max_memory_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                }
                history.append(row)
                print(
                    json.dumps({k: v for k, v in row.items() if isinstance(v, (int, float, str))}),
                    flush=True,
                )
            if args.max_iters and iteration >= args.max_iters:
                stop_early = True
                break

        if teacher is not None:
            teacher_payload["unchanged"] = (
                not teacher_payload["requires_grad"]
                and teacher_payload["parameter_checksum_before"] == teacher_checksum(teacher)
                and all(p.grad is None for p in teacher.parameters())
            )
            if not teacher_payload["unchanged"]:
                raise RuntimeError("teacher parameter state changed during V2 training")

        checkpoint = {
            "state_dict": model.module.state_dict(),
            "optimizer": optimizer.state_dict(),
            "meta": dict(metadata, epoch=epoch + 1),
        }
        torch.save(checkpoint, latest)
        print(
            json.dumps(
                {"epoch_end": epoch + 1, "elapsed_total_sec": time.perf_counter() - wall_start}
            ),
            flush=True,
        )
        if stop_early:
            break

    final_checkpoint = work_dir / (
        "smoke.pth" if stop_early else "epoch_{}.pth".format(args.epochs)
    )
    torch.save(checkpoint, final_checkpoint)
    for handle in handles:
        handle.remove()
    selector_grad_count = sum(p.grad is not None for p in selectors.parameters())
    del checkpoint, model, optimizer, selectors, teacher
    gc.collect()
    torch.cuda.empty_cache()

    reload_model = build_detector(
        cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg")
    )
    saved = torch.load(final_checkpoint, map_location="cpu")
    incompatible = reload_model.load_state_dict(saved["state_dict"], strict=True)
    checkpoint_reload = {
        "missing": list(incompatible.missing_keys),
        "unexpected": list(incompatible.unexpected_keys),
    }
    if checkpoint_reload != {"missing": [], "unexpected": []}:
        raise RuntimeError("strict checkpoint reload failed: {}".format(checkpoint_reload))
    if latest != final_checkpoint and latest.exists():
        latest.unlink()

    result = {
        **metadata,
        "status": "PASS",
        "scope": "v2_smoke_no_ap" if stop_early else "v2_train_no_ap",
        "max_iters": args.max_iters,
        "dataset_length": len(dataset),
        "annotation_sha256": base.sha256(args.ann_file),
        "student_initialization": init_info,
        "teacher": teacher_payload,
        "history": history,
        "selector_token_records_count": token_count,
        "selector_token_records_tail": list(token_records),
        "selector_gradient_parameter_count": selector_grad_count,
        "final_checkpoint": str(final_checkpoint),
        "final_checkpoint_bytes": final_checkpoint.stat().st_size,
        "final_checkpoint_sha256": base.sha256(final_checkpoint),
        "checkpoint_reload": checkpoint_reload,
        "total_wall_sec": time.perf_counter() - wall_start,
        "max_memory_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
    }
    with (work_dir / "train_result.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False, allow_nan=False)
    marker = "V2_SMOKE_PASS" if stop_early else "V2_TRAIN_PASS"
    print(
        "{} method={} sparsity={}".format(marker, args.requested_method, args.sparsity_tag),
        flush=True,
    )


if __name__ == "__main__":
    main()
