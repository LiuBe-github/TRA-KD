#!/usr/bin/env python3
"""Post-training unified-FP32 batch-1 efficiency benchmark for trained SViT checkpoints.

Reuses the exact runtime checks, 200-image deterministic val2017 sampling,
token-selector forward hooks, CUDA synchronization, warm-up and 3-repeat timing
protocol from `benchmark_svit_fp32.py`, while allowing explicit verification and
benchmarking of post-training P4/P5/P6 student checkpoints (one model per process).
"""

import argparse
import pathlib
import pprint
import sys
import traceback

import torch
from mmcv import Config
from mmdet.datasets import CocoDataset
from mmdet.models import build_detector

import benchmark_svit_fp32 as bench

SCHEMA = "hscd-svit-post-train-fp32-efficiency-v1"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified-FP32 batch-1 efficiency benchmark for a trained SViT checkpoint."
    )
    parser.add_argument(
        "--label", required=True, help="Unique model/variant label, e.g. p5_dynamic_seed1."
    )
    parser.add_argument(
        "--checkpoint-path", required=True, help="Absolute path to trained .pth file."
    )
    parser.add_argument("--expected-sha256", default=None, help="Optional expected SHA-256 lock.")
    parser.add_argument(
        "--config-rel",
        default="configs/mask_rcnn/svit-adapter-t-0.5x-ftune.py",
        help="Config path relative to --repo.",
    )
    parser.add_argument("--selective", action="store_true", default=True)
    parser.add_argument(
        "--dense-reference", action="store_true", help="Benchmark dense ViT-Adapter-T anchor."
    )
    parser.add_argument("--output", required=True, help="Output directory for this target.")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--coco-root", required=True)
    parser.add_argument("--images", type=int, default=200)
    parser.add_argument("--e2e-warmup", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--model-images", type=int, default=20)
    parser.add_argument("--model-warmup", type=int, default=100)
    parser.add_argument("--model-iters", type=int, default=200)
    parser.add_argument("--backbone-iters", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-any-gpu", action="store_true")
    args = parser.parse_args()

    if args.dense_reference:
        args.selective = False
        args.config_rel = "configs/mask_rcnn/vit-adapter-t-3x.py"

    if args.dry_run:
        args.images = min(args.images, 8)
        args.e2e_warmup = min(args.e2e_warmup, 2)
        args.repeats = min(args.repeats, 1)
        args.model_images = min(args.model_images, 4)
        args.model_warmup = min(args.model_warmup, 3)
        args.model_iters = min(args.model_iters, 5)
        args.backbone_iters = min(args.backbone_iters, 5)
    return args


def build_trained_model(args):
    repo = pathlib.Path(args.repo)
    config_path = repo / args.config_rel
    if not config_path.is_file():
        bench.fail("config not found: {}".format(config_path))

    checkpoint_path = pathlib.Path(args.checkpoint_path)
    if not checkpoint_path.is_file():
        bench.fail("checkpoint not found: {}".format(checkpoint_path))
    actual_size = checkpoint_path.stat().st_size
    actual_sha = bench.sha256_file(checkpoint_path)
    if args.expected_sha256 and actual_sha != args.expected_sha256:
        bench.fail(
            "checkpoint SHA-256 mismatch for {}: expected={} actual={}".format(
                args.label, args.expected_sha256, actual_sha
            )
        )

    cfg = Config.fromfile(str(config_path))
    original_fp16 = cfg.get("fp16", None)
    cfg.model.pretrained = None
    cfg.model.backbone.pretrained = None
    cfg.model.train_cfg = None
    cfg.fp16 = None
    cfg.data.test.test_mode = True
    cfg.data.test.samples_per_gpu = 1
    cfg.data.test.ann_file = str(
        pathlib.Path(args.coco_root) / "annotations" / "instances_val2017.json"
    )
    cfg.data.test.img_prefix = str(pathlib.Path(args.coco_root) / "val2017") + "/"

    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    raw = torch.load(str(checkpoint_path), map_location="cpu")
    state_dict = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
    incompatible = model.load_state_dict(state_dict, strict=True)
    meta = (raw.get("meta") or {}) if isinstance(raw, dict) else {}

    model.CLASSES = list(meta.get("CLASSES") or CocoDataset.CLASSES)
    model.cfg = cfg
    model.to(bench.GPU_DEVICE)
    model.float()
    model.eval()

    param_dtypes = sorted({str(p.dtype) for p in model.parameters()})
    float_buffer_dtypes = sorted({str(b.dtype) for b in model.buffers() if b.is_floating_point()})
    expected_model_type = "GumbelTwoStageDetector" if args.selective else "MaskRCNN"
    expected_backbone_type = "SelectiveViTAdapter" if args.selective else "ViTAdapter"

    checks = {
        "checkpoint_exists": True,
        "checkpoint_sha256": (args.expected_sha256 is None) or (actual_sha == args.expected_sha256),
        "strict_state_dict_reload": (not incompatible.missing_keys)
        and (not incompatible.unexpected_keys),
        "fp16_config_disabled": cfg.get("fp16", None) is None,
        "model_type": type(model).__name__ == expected_model_type,
        "backbone_type": type(model.backbone).__name__ == expected_backbone_type,
        "fp32_parameters_only": param_dtypes == ["torch.float32"],
        "fp32_float_buffers_only": float_buffer_dtypes in ([], ["torch.float32"]),
    }
    model_info = {
        "class": type(model).__name__,
        "backbone_class": type(model.backbone).__name__,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "parameter_dtypes": param_dtypes,
        "float_buffer_dtypes": float_buffer_dtypes,
        "checkpoint_meta": meta,
        "checkpoint_bytes": actual_size,
    }
    precision = {
        "mode": "FP32",
        "fp16_config_original": original_fp16,
        "fp16_config_effective": None,
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
    }
    return cfg, model, checkpoint_path, actual_sha, model_info, precision, checks


def main():
    args = parse_args()
    output_dir = pathlib.Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "result.json").exists():
        bench.fail("result.json already exists; refusing to overwrite {}".format(output_dir))

    started_at = bench.iso_now()
    print("[post-bench] label={} start={}".format(args.label, started_at), flush=True)

    environment, runtime_checks = bench.verify_runtime(args)
    coco_root, val_ann, val_dir, sample_paths, sampling = bench.select_images(args)
    cfg, model, checkpoint_path, checkpoint_sha, model_info, precision, model_checks = (
        build_trained_model(args)
    )

    selective_modules, pending, token_state = bench.install_token_hooks(model)
    checks = {}
    checks.update(runtime_checks)
    checks.update(model_checks)
    checks["cuda_extension_loaded"] = bool(bench.svit_ops.__file__)
    checks["selective_module_count_expected"] = (
        len(selective_modules) == 9 if args.selective else len(selective_modules) == 0
    )
    checks["sampled_images_all_exist"] = all(pathlib.Path(p).is_file() for p in sample_paths)
    checks["val2017_image_count_5000"] = sampling["val_images_total"] == bench.EXPECTED_VAL_IMAGES
    checks["val2017_annotation_sha256"] = (
        sampling["val_annotation_sha256"] == bench.EXPECTED_VAL_ANN_SHA256
    )

    repo = pathlib.Path(args.repo)
    git_head = bench.run_command(["git", "-C", str(repo), "rev-parse", "HEAD"])
    checks["repo_commit"] = bool(
        git_head.returncode == 0 and git_head.stdout.strip() == bench.EXPECTED_COMMIT
    )

    failed_checks = [k for k, v in checks.items() if not v]
    checks["all_ok"] = not failed_checks
    checks["failed"] = failed_checks
    if failed_checks:
        bench.write_json(
            output_dir / "failure.json",
            {"schema": SCHEMA, "label": args.label, "checks": checks, "failed": failed_checks},
        )
        bench.fail("integrity checks failed: {}".format(", ".join(failed_checks)))

    protocol = {
        "schema": SCHEMA,
        "created_at": started_at,
        "label": args.label,
        "dry_run": bool(args.dry_run),
        "command": " ".join(sys.argv),
        "repo_commit": git_head.stdout.strip(),
        "config": {
            "path": str((repo / args.config_rel).resolve()),
            "sha256": bench.sha256_file(repo / args.config_rel),
        },
        "checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "bytes": checkpoint_path.stat().st_size,
            "sha256": checkpoint_sha,
            "expected_sha256": args.expected_sha256,
        },
        "sampling": sampling,
        "precision": precision,
        "environment": environment,
    }
    bench.write_json(output_dir / "protocol.json", protocol)
    (output_dir / "effective_config.py").write_text(
        "cfg = " + pprint.pformat(cfg._cfg_dict.to_dict(), width=100) + "\n",
        encoding="utf-8",
    )

    weights_allocated = bench.current_allocated_mib()
    weights_reserved = bench.current_reserved_mib()
    process_peak_allocated = weights_allocated
    process_peak_reserved = weights_reserved
    torch.cuda.reset_peak_memory_stats()

    e2e = bench.run_e2e(
        args, model, selective_modules, pending, token_state, sample_paths, output_dir
    )
    process_peak_allocated = max(process_peak_allocated, bench.peak_allocated_mib())
    process_peak_reserved = max(process_peak_reserved, bench.peak_reserved_mib())

    model_paths = sample_paths[:: max(1, len(sample_paths) // args.model_images)][
        : args.model_images
    ]
    gpu_data = bench.build_gpu_data(cfg, model_paths, torch.device(bench.GPU_DEVICE))
    model_only = bench.run_model_only(args, model, gpu_data, output_dir)
    process_peak_allocated = max(process_peak_allocated, bench.peak_allocated_mib())
    process_peak_reserved = max(process_peak_reserved, bench.peak_reserved_mib())

    backbone_only = bench.run_backbone_only(args, model, gpu_data, output_dir)
    process_peak_allocated = max(process_peak_allocated, bench.peak_allocated_mib())
    process_peak_reserved = max(process_peak_reserved, bench.peak_reserved_mib())

    result = {
        "schema": SCHEMA,
        "created_at": bench.iso_now(),
        "started_at": started_at,
        "dry_run": bool(args.dry_run),
        "label": args.label,
        "checks": checks,
        "protocol": protocol,
        "model": model_info,
        "e2e": e2e,
        "model_only": model_only,
        "backbone_only": backbone_only,
        "memory": {
            "weights_allocated_MiB": weights_allocated,
            "weights_reserved_MiB": weights_reserved,
            "process_peak_allocated_MiB": process_peak_allocated,
            "process_peak_reserved_MiB": process_peak_reserved,
            "gpu_total_MiB": environment["gpu_total_memory_MiB"],
        },
    }
    bench.write_json(output_dir / "result.json", result)
    print(
        "POST_TRAIN_BENCHMARK_PASS label={} e2e_fps={:.3f} model_fps={:.3f} backbone_fps={:.3f} keep_macro={:.4f}".format(
            args.label,
            e2e["pooled"]["fps"],
            model_only["pooled"]["fps"],
            backbone_only["pooled"]["fps"],
            e2e["token_usage"]["macro_mean_keep_ratio"],
        ),
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(3)
