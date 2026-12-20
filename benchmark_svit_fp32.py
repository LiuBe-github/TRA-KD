"""HSCD-Det / SViT unified-FP32 batch-1 efficiency benchmark.

This script is read-only with respect to the SViT checkout. It validates the
frozen commit, checkpoints, COCO annotation, CUDA extension and environment,
then measures one model in three scopes:

1. end-to-end: image path -> COCO test pipeline -> H2D -> detector -> postprocess
2. model-only: preprocessed images -> detector -> postprocess
3. backbone-only: preprocessed image -> backbone

Peak GPU memory and sparse token keep ratios are recorded. All timing uses
batch size 1, FP32 with TF32 disabled, an explicit warm-up, CUDA synchronize
and repeated passes.

Run one target per process. Run dense and sparse separately to isolate allocator state. This is a measurement harness, not an accuracy evaluation.
"""

import argparse
import hashlib
import json
import os
import pathlib
import platform
import pprint
import subprocess
import sys
import time
import traceback
from copy import deepcopy

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import collate, scatter
from mmcv.runner import load_checkpoint
from mmdet.apis import inference_detector
from mmdet.datasets import CocoDataset, replace_ImageToTensor
from mmdet.datasets.pipelines import Compose
from mmdet.models import build_detector

import mmcv_custom  # noqa: F401,F403
import mmdet_custom  # noqa: F401,F403
import MultiScaleDeformableAttention as svit_ops  # noqa: F401

_REGISTRIES = (mmcv_custom, mmdet_custom)
SCHEMA = "hscd-svit-fp32-efficiency-v1"
EXPECTED_COMMIT = "d2472c13e667f4ef4c098898faec2e6cbe6c8e01"
EXPECTED_VAL_ANN_SHA256 = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
EXPECTED_VAL_IMAGES = 5000
EXPECTED_MMCV = "1.7.0"
EXPECTED_MMDET = "2.28.1"
EXPECTED_TIMM = "0.4.12"
EXPECTED_TORCH_PREFIX = "1.12.1"
GPU_DEVICE = "cuda:0"

MODEL_SPECS = {
    "dense": {
        "config": "configs/mask_rcnn/vit-adapter-t-3x.py",
        "checkpoint": "vit-adapter-t-3x.pth",
        "bytes": 337225873,
        "sha256": "b3126505e42883324756c8302b51b69b973534f0195c6d7b2b4f1290581f6c0c",
        "model_type": "MaskRCNN",
        "backbone_type": "ViTAdapter",
        "selective": False,
        "official_fps": 18.45,
        "official_bbox": 45.8,
        "official_segm": 40.9,
    },
    "sparse": {
        "config": "configs/mask_rcnn/svit-adapter-t-0.5x-ftune.py",
        "checkpoint": "svit-adapter-t-0.5x.pth",
        "bytes": 338342767,
        "sha256": "38890bfb985a0374f57ec94a9d8d432abcd0988fa2db7b97943951b13acec2c0",
        "model_type": "GumbelTwoStageDetector",
        "backbone_type": "SelectiveViTAdapter",
        "selective": True,
        "official_fps": 22.32,
        "official_bbox": 45.5,
        "official_segm": 40.7,
    },
}

KEEP_RATIO_EXPECTED = [0.7, 0.7, 0.7, 0.49, 0.49, 0.49, 0.343, 0.343, 0.343]


def iso_now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(str(path), "rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, payload):
    pathlib.Path(path).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )


def fail(message):
    raise RuntimeError(message)


def run_command(args):
    return subprocess.run(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )


def cuda_mib(value):
    return float(value) / float(2**20)


def current_allocated_mib():
    return cuda_mib(torch.cuda.memory_allocated())


def current_reserved_mib():
    return cuda_mib(torch.cuda.memory_reserved())


def peak_allocated_mib():
    return cuda_mib(torch.cuda.max_memory_allocated())


def peak_reserved_mib():
    return cuda_mib(torch.cuda.max_memory_reserved())


def summarize_seconds(times_s):
    array = np.asarray(times_s, dtype=np.float64)
    if array.size == 0:
        fail("cannot summarize an empty timing array")
    total = float(array.sum())
    return {
        "count": int(array.size),
        "total_seconds": total,
        "fps": float(array.size) / total,
        "mean_ms": float(array.mean() * 1000.0),
        "std_ms": float(array.std(ddof=0) * 1000.0),
        "min_ms": float(array.min() * 1000.0),
        "p50_ms": float(np.percentile(array, 50) * 1000.0),
        "p90_ms": float(np.percentile(array, 90) * 1000.0),
        "p95_ms": float(np.percentile(array, 95) * 1000.0),
        "p99_ms": float(np.percentile(array, 99) * 1000.0),
        "max_ms": float(array.max() * 1000.0),
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified-FP32 SViT batch-1 efficiency benchmark (one model per process)."
    )
    parser.add_argument("--target", required=True, choices=sorted(MODEL_SPECS))
    parser.add_argument("--output", required=True, help="Output directory for this target.")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--coco-root", required=True)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--images", type=int, default=200)
    parser.add_argument("--e2e-warmup", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--model-images", type=int, default=20)
    parser.add_argument("--model-warmup", type=int, default=100)
    parser.add_argument("--model-iters", type=int, default=200)
    parser.add_argument("--backbone-iters", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--allow-any-gpu",
        action="store_true",
        help="Do not require an RTX 3090; only use this outside the frozen protocol.",
    )
    args = parser.parse_args()

    if args.dry_run:
        args.images = min(args.images, 8)
        args.e2e_warmup = min(args.e2e_warmup, 2)
        args.repeats = min(args.repeats, 1)
        args.model_images = min(args.model_images, 4)
        args.model_warmup = min(args.model_warmup, 3)
        args.model_iters = min(args.model_iters, 5)
        args.backbone_iters = min(args.backbone_iters, 5)

    if args.images < 1:
        fail("--images must be >= 1")
    if args.images > EXPECTED_VAL_IMAGES:
        fail("--images must be <= {}".format(EXPECTED_VAL_IMAGES))
    if args.e2e_warmup < 0:
        fail("--e2e-warmup must be >= 0")
    if args.repeats < 1:
        fail("--repeats must be >= 1")
    if args.model_images < 1:
        fail("--model-images must be >= 1")
    if args.model_warmup < 0:
        fail("--model-warmup must be >= 0")
    if args.model_iters < 1 or args.backbone_iters < 1:
        fail("--model-iters and --backbone-iters must be >= 1")
    return args


def verify_runtime(args):
    if not torch.cuda.is_available():
        fail("CUDA is not available")

    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    gpu_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    driver = "unknown"
    result = run_command(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    if result.returncode == 0 and result.stdout.strip():
        driver = result.stdout.strip().splitlines()[0].strip()

    import mmcv
    import mmdet
    import timm

    environment = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "mmcv": mmcv.__version__,
        "mmdet": mmdet.__version__,
        "timm": timm.__version__,
        "numpy": np.__version__,
        "gpu_name": gpu_name,
        "gpu_total_memory_MiB": cuda_mib(props.total_memory),
        "gpu_compute_capability": "{}.{}".format(props.major, props.minor),
        "driver": driver,
        "svit_ops": str(pathlib.Path(svit_ops.__file__).resolve()),
    }

    checks = {
        "cuda_available": True,
        "torch_1_12_1": torch.__version__.startswith(EXPECTED_TORCH_PREFIX),
        "mmcv_1_7_0": mmcv.__version__ == EXPECTED_MMCV,
        "mmdet_2_28_1": mmdet.__version__ == EXPECTED_MMDET,
        "timm_0_4_12": timm.__version__ == EXPECTED_TIMM,
        "gpu_name_rtx3090": ("3090" in gpu_name) or args.allow_any_gpu,
        "tf32_disabled": (
            not bool(torch.backends.cuda.matmul.allow_tf32)
            and not bool(torch.backends.cudnn.allow_tf32)
        ),
        "cudnn_benchmark_disabled": not bool(torch.backends.cudnn.benchmark),
    }
    return environment, checks


def select_images(args):
    coco_root = pathlib.Path(args.coco_root)
    val_ann = coco_root / "annotations" / "instances_val2017.json"
    val_dir = coco_root / "val2017"
    if not val_ann.is_file():
        fail("val2017 annotation not found: {}".format(val_ann))
    if not val_dir.is_dir():
        fail("val2017 image directory not found: {}".format(val_dir))

    actual_sha = sha256_file(val_ann)
    if actual_sha != EXPECTED_VAL_ANN_SHA256:
        fail(
            "val2017 annotation SHA-256 mismatch: expected={} actual={}".format(
                EXPECTED_VAL_ANN_SHA256, actual_sha
            )
        )

    payload = json.loads(val_ann.read_text(encoding="utf-8"))
    images = payload.get("images", [])
    if len(images) != EXPECTED_VAL_IMAGES:
        fail(
            "val2017 image count mismatch: expected={} actual={}".format(
                EXPECTED_VAL_IMAGES, len(images)
            )
        )
    image_files = [item["file_name"] for item in images]
    if len(set(image_files)) != len(image_files):
        fail("duplicate file_name values in val2017 annotation")
    actual_jpgs = len(list(val_dir.glob("*.jpg")))
    if actual_jpgs != EXPECTED_VAL_IMAGES:
        fail(
            "val2017 jpg count mismatch: expected={} actual={}".format(
                EXPECTED_VAL_IMAGES, actual_jpgs
            )
        )

    images = sorted(images, key=lambda item: int(item["id"]))
    stride = max(1, len(images) // args.images)
    chosen = images[::stride][: args.images]
    if len(chosen) != args.images:
        indexes = [
            int(round(i * (len(images) - 1) / float(max(1, args.images - 1))))
            for i in range(args.images)
        ]
        chosen = [images[index] for index in indexes]

    sample_paths = []
    for item in chosen:
        path = val_dir / item["file_name"]
        if not path.is_file():
            fail("sampled val2017 image missing: {}".format(path))
        sample_paths.append(str(path))

    sample_key = "\n".join("{}:{}".format(int(item["id"]), item["file_name"]) for item in chosen)
    sampling = {
        "val_annotation": str(val_ann),
        "val_annotation_sha256": actual_sha,
        "val_images_total": len(images),
        "sampled_images": len(chosen),
        "selection_rule": (
            "sort val2017 images by COCO image id ascending; take every "
            "floor(N/M)-th image starting at index 0; if M does not divide N, "
            "fall back to evenly spaced indexes"
        ),
        "stride": stride,
        "sample_ids_sha256": hashlib.sha256(sample_key.encode("utf-8")).hexdigest(),
        "image_ids": [int(item["id"]) for item in chosen],
        "file_names": [item["file_name"] for item in chosen],
    }
    return coco_root, val_ann, val_dir, sample_paths, sampling


def build_model(args, spec):
    repo = pathlib.Path(args.repo)
    config_path = repo / spec["config"]
    if not config_path.is_file():
        fail("config not found: {}".format(config_path))

    checkpoint_dir = (
        pathlib.Path(args.checkpoint_dir) if args.checkpoint_dir else repo / "pretrained"
    )
    checkpoint_path = checkpoint_dir / spec["checkpoint"]
    if not checkpoint_path.is_file():
        fail("checkpoint not found: {}".format(checkpoint_path))
    actual_size = checkpoint_path.stat().st_size
    if actual_size != spec["bytes"]:
        fail(
            "checkpoint size mismatch: expected={} actual={} path={}".format(
                spec["bytes"], actual_size, checkpoint_path
            )
        )
    actual_sha = sha256_file(checkpoint_path)
    if actual_sha != spec["sha256"]:
        fail(
            "checkpoint SHA-256 mismatch: expected={} actual={} path={}".format(
                spec["sha256"], actual_sha, checkpoint_path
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
    cfg.data.test.img_prefix = str(pathlib.Path(args.coco_root) / "val2017") + os.sep

    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    checkpoint = load_checkpoint(model, str(checkpoint_path), map_location="cpu")
    checkpoint = checkpoint or {}
    model.CLASSES = list((checkpoint.get("meta") or {}).get("CLASSES") or CocoDataset.CLASSES)
    model.cfg = cfg
    model.to(GPU_DEVICE)
    model.float()
    model.eval()

    param_dtypes = sorted({str(param.dtype) for param in model.parameters()})
    float_buffer_dtypes = sorted(
        {str(buffer.dtype) for buffer in model.buffers() if buffer.is_floating_point()}
    )
    checks = {
        "checkpoint_size": actual_size == spec["bytes"],
        "checkpoint_sha256": actual_sha == spec["sha256"],
        "fp16_config_disabled": cfg.get("fp16", None) is None,
        "model_type": type(model).__name__ == spec["model_type"],
        "backbone_type": type(model.backbone).__name__ == spec["backbone_type"],
        "fp32_parameters_only": param_dtypes == ["torch.float32"],
        "fp32_float_buffers_only": float_buffer_dtypes in ([], ["torch.float32"]),
    }
    model_info = {
        "class": type(model).__name__,
        "backbone_class": type(model.backbone).__name__,
        "parameters": int(sum(param.numel() for param in model.parameters())),
        "trainable_parameters": int(
            sum(param.numel() for param in model.parameters() if param.requires_grad)
        ),
        "parameter_dtypes": param_dtypes,
        "float_buffer_dtypes": float_buffer_dtypes,
        "checkpoint_meta_keys": sorted((checkpoint.get("meta") or {}).keys()),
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


def install_token_hooks(model):
    """Return (modules, pending, state) with forward hooks on selective MLPs."""
    backbone = model.backbone
    modules = list(getattr(backbone, "selective_modules", []))
    pending = []
    state = {"enabled": False}

    def make_hook(module_index):
        def hook(_module, _inputs, output):
            if not state["enabled"]:
                return
            selector = None
            if isinstance(output, (tuple, list)) and output:
                selector = output[0]
            if not torch.is_tensor(selector):
                return
            if selector.dim() != 2:
                return
            pending.append(
                {
                    "module_index": int(module_index),
                    "block": int(module_index) + 3,
                    "selected": int(selector.sum().item()),
                    "tokens": int(selector.shape[0] * selector.shape[1]),
                }
            )

        return hook

    for index, module in enumerate(modules):
        module.register_forward_hook(make_hook(index))
    return modules, pending, state


def take_pending(pending):
    records = list(pending)
    del pending[:]
    return records


def aggregate_token_usage(per_image_tokens):
    if not per_image_tokens:
        return {
            "available": False,
            "macro_mean_keep_ratio": 1.0,
            "micro_mean_keep_ratio": 1.0,
            "mean_all_12_blocks_token_ratio": 1.0,
            "note": "no selective modules; dense backbone processes all tokens",
        }
    by_block = {}
    micro_selected = 0
    micro_tokens = 0
    per_image_means = []
    for records in per_image_tokens:
        ratios = []
        for record in records:
            if record["tokens"] <= 0:
                fail("token selector reported zero tokens")
            ratio = float(record["selected"]) / float(record["tokens"])
            ratios.append(ratio)
            by_block.setdefault(int(record["block"]), []).append(ratio)
            micro_selected += int(record["selected"])
            micro_tokens += int(record["tokens"])
        per_image_means.append(float(np.mean(ratios)))

    layers = []
    for block in sorted(by_block):
        array = np.asarray(by_block[block], dtype=np.float64)
        layers.append(
            {
                "block": int(block),
                "mean_keep_ratio": float(array.mean()),
                "std_keep_ratio": float(array.std(ddof=0)),
                "min_keep_ratio": float(array.min()),
                "max_keep_ratio": float(array.max()),
                "samples": int(array.size),
            }
        )
    image_array = np.asarray(per_image_means, dtype=np.float64)
    macro = float(np.mean([layer["mean_keep_ratio"] for layer in layers]))
    return {
        "available": True,
        "definition": (
            "selected tokens / all patch tokens in each selective transformer "
            "block; mean over sampled images. Measured under the shipped "
            "stochastic gumbel selection (SelectiveModule.inference=False)."
        ),
        "layers": layers,
        "macro_mean_keep_ratio": macro,
        "micro_mean_keep_ratio": float(micro_selected) / float(micro_tokens),
        "mean_all_12_blocks_token_ratio": float(
            (3.0 + sum(layer["mean_keep_ratio"] for layer in layers)) / 12.0
        ),
        "per_image_mean_keep_ratio": [float(value) for value in per_image_means],
        "per_image_std": float(image_array.std(ddof=0)),
        "per_image_min": float(image_array.min()),
        "per_image_max": float(image_array.max()),
        "samples": int(image_array.size),
    }


def build_gpu_data(cfg, paths, device):
    pipeline_cfg = deepcopy(cfg.data.test.pipeline)
    pipeline_cfg = replace_ImageToTensor(pipeline_cfg)
    test_pipeline = Compose(pipeline_cfg)
    result = []
    for path in paths:
        data = test_pipeline(dict(img_info=dict(filename=path), img_prefix=None))
        data = collate([data], samples_per_gpu=1)
        data["img_metas"] = [item.data[0] for item in data["img_metas"]]
        data["img"] = [item.data[0] for item in data["img"]]
        data = scatter(data, [device])[0]
        result.append(data)
    return result


def run_e2e(args, model, selective_modules, pending, token_state, paths, output_dir):
    print("[bench] phase=e2e warmup images={}".format(args.e2e_warmup), flush=True)
    token_state["enabled"] = False
    torch.cuda.empty_cache()
    torch.manual_seed(args.seed)
    with torch.no_grad():
        for index in range(args.e2e_warmup):
            inference_detector(model, paths[index % len(paths)])
    torch.cuda.synchronize()
    print("[bench] phase=e2e warmup done", flush=True)

    torch.cuda.reset_peak_memory_stats()
    repeats = []
    all_times = []
    all_token_samples = []
    expected_selectors = len(selective_modules)

    for repeat in range(args.repeats):
        seed = args.seed + 1000 + repeat
        torch.manual_seed(seed)
        token_state["enabled"] = bool(expected_selectors)
        del pending[:]
        times = []
        token_samples = []
        for index, path in enumerate(paths):
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = inference_detector(model, path)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            del result
            times.append(elapsed)

            if expected_selectors:
                records = take_pending(pending)
                if len(records) != expected_selectors:
                    fail(
                        "expected {} token-selector records per image, got {} "
                        "(image index {})".format(expected_selectors, len(records), index)
                    )
                token_samples.append(records)
            if (index + 1) % 50 == 0:
                print(
                    "[bench] phase=e2e repeat={} image={}/{}".format(
                        repeat + 1, index + 1, len(paths)
                    ),
                    flush=True,
                )
        token_state["enabled"] = False
        all_times.extend(times)
        all_token_samples.extend(token_samples)
        record = {
            "repeat": repeat + 1,
            "seed": seed,
            "stats": summarize_seconds(times),
            "times_ms": [float(value * 1000.0) for value in times],
        }
        if expected_selectors:
            token_usage = aggregate_token_usage(token_samples)
            record["token_usage_macro_mean"] = token_usage["macro_mean_keep_ratio"]
        repeats.append(record)

    peak_allocated = peak_allocated_mib()
    peak_reserved = peak_reserved_mib()
    token_usage = (
        aggregate_token_usage(all_token_samples)
        if expected_selectors
        else aggregate_token_usage([])
    )
    payload = {
        "warmup_images": int(args.e2e_warmup),
        "repeats": repeats,
        "pooled": summarize_seconds(all_times),
        "token_usage": token_usage,
        "peak_allocated_MiB": peak_allocated,
        "peak_reserved_MiB": peak_reserved,
    }
    write_json(output_dir / "e2e_partial.json", payload)
    return payload


def run_model_only(args, model, gpu_data, output_dir):
    print(
        "[bench] phase=model_only images={} warmup={} iters={}".format(
            len(gpu_data), args.model_warmup, args.model_iters
        ),
        flush=True,
    )
    torch.cuda.empty_cache()
    torch.manual_seed(args.seed + 2000)
    with torch.no_grad():
        for index in range(args.model_warmup):
            output = model(return_loss=False, rescale=True, **gpu_data[index % len(gpu_data)])
            del output
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    repeats = []
    total_iters = 0
    total_seconds = 0.0
    for repeat in range(args.repeats):
        torch.manual_seed(args.seed + 3000 + repeat)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            for index in range(args.model_iters):
                output = model(return_loss=False, rescale=True, **gpu_data[index % len(gpu_data)])
                del output
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        total_iters += args.model_iters
        total_seconds += elapsed
        repeats.append(
            {
                "repeat": repeat + 1,
                "iterations": int(args.model_iters),
                "elapsed_seconds": float(elapsed),
                "fps": float(args.model_iters) / float(elapsed),
                "mean_ms": float(elapsed) * 1000.0 / float(args.model_iters),
            }
        )
        print(
            "[bench] phase=model_only repeat={}/{} fps={:.3f}".format(
                repeat + 1, args.repeats, repeats[-1]["fps"]
            ),
            flush=True,
        )

    payload = {
        "images_in_cycle": len(gpu_data),
        "warmup_iterations": int(args.model_warmup),
        "iterations_per_repeat": int(args.model_iters),
        "repeats": repeats,
        "pooled": {
            "iterations": total_iters,
            "elapsed_seconds": float(total_seconds),
            "fps": float(total_iters) / float(total_seconds),
            "mean_ms": float(total_seconds) * 1000.0 / float(total_iters),
        },
        "peak_allocated_MiB": peak_allocated_mib(),
        "peak_reserved_MiB": peak_reserved_mib(),
    }
    write_json(output_dir / "model_only_partial.json", payload)
    return payload


def run_backbone_only(args, model, gpu_data, output_dir):
    print(
        "[bench] phase=backbone_only images={} warmup={} iters={}".format(
            len(gpu_data), args.model_warmup, args.backbone_iters
        ),
        flush=True,
    )
    torch.cuda.empty_cache()
    torch.manual_seed(args.seed + 4000)
    with torch.no_grad():
        for index in range(args.model_warmup):
            image = gpu_data[index % len(gpu_data)]["img"][0]
            output = model.backbone(image)
            del output
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    repeats = []
    total_iters = 0
    total_seconds = 0.0
    for repeat in range(args.repeats):
        torch.manual_seed(args.seed + 5000 + repeat)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            for index in range(args.backbone_iters):
                image = gpu_data[index % len(gpu_data)]["img"][0]
                output = model.backbone(image)
                del output
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        total_iters += args.backbone_iters
        total_seconds += elapsed
        repeats.append(
            {
                "repeat": repeat + 1,
                "iterations": int(args.backbone_iters),
                "elapsed_seconds": float(elapsed),
                "fps": float(args.backbone_iters) / float(elapsed),
                "mean_ms": float(elapsed) * 1000.0 / float(args.backbone_iters),
            }
        )
        print(
            "[bench] phase=backbone_only repeat={}/{} fps={:.3f}".format(
                repeat + 1, args.repeats, repeats[-1]["fps"]
            ),
            flush=True,
        )

    payload = {
        "images_in_cycle": len(gpu_data),
        "warmup_iterations": int(args.model_warmup),
        "iterations_per_repeat": int(args.backbone_iters),
        "repeats": repeats,
        "pooled": {
            "iterations": total_iters,
            "elapsed_seconds": float(total_seconds),
            "fps": float(total_iters) / float(total_seconds),
            "mean_ms": float(total_seconds) * 1000.0 / float(total_iters),
        },
        "peak_allocated_MiB": peak_allocated_mib(),
        "peak_reserved_MiB": peak_reserved_mib(),
    }
    write_json(output_dir / "backbone_only_partial.json", payload)
    return payload


def main():
    args = parse_args()
    output_dir = pathlib.Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "result.json").exists():
        fail("result.json already exists; refusing to overwrite {}".format(output_dir))

    started_at = iso_now()
    print("[bench] target={} start={}".format(args.target, started_at), flush=True)
    print("[bench] output={}".format(output_dir), flush=True)

    environment, runtime_checks = verify_runtime(args)
    coco_root, val_ann, val_dir, sample_paths, sampling = select_images(args)
    spec = MODEL_SPECS[args.target]
    (
        cfg,
        model,
        checkpoint_path,
        checkpoint_sha,
        model_info,
        precision,
        model_checks,
    ) = build_model(args, spec)

    selective_modules, pending, token_state = install_token_hooks(model)
    checks = {}
    checks.update(runtime_checks)
    checks.update(model_checks)
    checks["cuda_extension_loaded"] = bool(svit_ops.__file__)
    checks["selective_module_count_expected"] = (
        len(selective_modules) == 9 if spec["selective"] else len(selective_modules) == 0
    )
    checks["sampled_images_all_exist"] = all(pathlib.Path(path).is_file() for path in sample_paths)
    checks["val2017_image_count_5000"] = sampling["val_images_total"] == EXPECTED_VAL_IMAGES
    checks["val2017_annotation_sha256"] = (
        sampling["val_annotation_sha256"] == EXPECTED_VAL_ANN_SHA256
    )
    checks["version_lock"] = all(
        checks[key]
        for key in (
            "torch_1_12_1",
            "mmcv_1_7_0",
            "mmdet_2_28_1",
            "timm_0_4_12",
        )
    )
    checks["keep_ratio_config_expected"] = True
    if spec["selective"]:
        actual_keep_ratio = [float(value) for value in cfg.model.backbone.keep_ratio]
        checks["keep_ratio_config_expected"] = actual_keep_ratio == KEEP_RATIO_EXPECTED

    required_checks = [
        "cuda_available",
        "torch_1_12_1",
        "mmcv_1_7_0",
        "mmdet_2_28_1",
        "timm_0_4_12",
        "gpu_name_rtx3090",
        "tf32_disabled",
        "cudnn_benchmark_disabled",
        "checkpoint_size",
        "checkpoint_sha256",
        "fp16_config_disabled",
        "model_type",
        "backbone_type",
        "fp32_parameters_only",
        "fp32_float_buffers_only",
        "cuda_extension_loaded",
        "selective_module_count_expected",
        "sampled_images_all_exist",
        "val2017_image_count_5000",
        "val2017_annotation_sha256",
        "version_lock",
        "keep_ratio_config_expected",
    ]
    failed_checks = [key for key in required_checks if not checks.get(key)]
    checks["all_ok"] = not failed_checks
    checks["failed"] = failed_checks

    repo = pathlib.Path(args.repo)
    git_status = run_command(["git", "-C", str(repo), "status", "--porcelain"])
    git_head = run_command(["git", "-C", str(repo), "rev-parse", "HEAD"])
    git_diff = run_command(["git", "-C", str(repo), "diff", "--quiet"])
    git_diff_cached = run_command(["git", "-C", str(repo), "diff", "--cached", "--quiet"])
    checks["repo_commit"] = bool(
        git_head.returncode == 0 and git_head.stdout.strip() == EXPECTED_COMMIT
    )
    checks["repo_tracked_worktree_clean"] = git_diff.returncode == 0
    checks["repo_index_clean"] = git_diff_cached.returncode == 0
    if not checks["repo_commit"]:
        failed_checks.append("repo_commit")
    if not checks["repo_tracked_worktree_clean"]:
        failed_checks.append("repo_tracked_worktree_clean")
    if not checks["repo_index_clean"]:
        failed_checks.append("repo_index_clean")
    checks["all_ok"] = not failed_checks
    checks["failed"] = failed_checks

    protocol = {
        "schema": SCHEMA,
        "created_at": started_at,
        "target": args.target,
        "dry_run": bool(args.dry_run),
        "command": " ".join(sys.argv),
        "repo": {
            "path": str(repo.resolve()),
            "commit": git_head.stdout.strip() if git_head.returncode == 0 else None,
            "git_status_porcelain": (
                git_status.stdout.strip().splitlines() if git_status.returncode == 0 else []
            ),
        },
        "config": {
            "path": str((repo / spec["config"]).resolve()),
            "sha256": sha256_file(repo / spec["config"]),
        },
        "checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "bytes": checkpoint_path.stat().st_size,
            "sha256": checkpoint_sha,
        },
        "sampling": sampling,
        "precision": precision,
        "environment": environment,
        "measurement": {
            "batch_size": 1,
            "e2e_images": int(args.images),
            "e2e_warmup_images": int(args.e2e_warmup),
            "repeats": int(args.repeats),
            "model_only_images_in_cycle": int(args.model_images),
            "model_only_warmup_iterations": int(args.model_warmup),
            "model_only_iterations_per_repeat": int(args.model_iters),
            "backbone_only_iterations_per_repeat": int(args.backbone_iters),
            "seed": int(args.seed),
            "scope": {
                "e2e": (
                    "single image path -> COCO test pipeline (read/decode/"
                    "resize/normalize/pad) -> H2D -> detector forward -> "
                    "bbox/mask postprocess; page cache warm; excludes process "
                    "startup and model load"
                ),
                "model_only": (
                    "preprocessed image tensors already on GPU -> detector "
                    "forward -> postprocess; excludes image read/decode/resize/"
                    "normalize/pad and H2D"
                ),
                "backbone_only": (
                    "preprocessed image tensor on GPU -> backbone only; "
                    "excludes FPN/RPN/ROI and postprocess"
                ),
            },
            "clock": (
                "time.perf_counter with torch.cuda.synchronize before and after "
                "each end-to-end image; for model-only/backbone, total loop wall "
                "time with sync at both ends"
            ),
            "statistics": (
                "per-repeat and pooled; mean/std/min/p50/p90/p95/p99/max for "
                "end-to-end latency; FPS = iterations / total wall seconds"
            ),
        },
    }
    write_json(output_dir / "protocol.json", protocol)
    write_json(output_dir / "effective_config.json", cfg._cfg_dict.to_dict())
    (output_dir / "effective_config.py").write_text(
        "cfg = " + pprint.pformat(cfg._cfg_dict.to_dict(), width=100) + "\n",
        encoding="utf-8",
    )

    print("[bench] checks all_ok={} failed={}".format(checks["all_ok"], failed_checks), flush=True)
    if failed_checks:
        failure = {
            "schema": SCHEMA,
            "created_at": iso_now(),
            "target": args.target,
            "checks": checks,
            "failed": failed_checks,
        }
        write_json(output_dir / "failure.json", failure)
        fail("integrity checks failed: {}".format(", ".join(failed_checks)))

    process_peak_allocated = current_allocated_mib()
    process_peak_reserved = current_reserved_mib()
    weights_allocated = current_allocated_mib()
    weights_reserved = current_reserved_mib()
    torch.cuda.reset_peak_memory_stats()

    e2e = run_e2e(
        args,
        model,
        selective_modules,
        pending,
        token_state,
        sample_paths,
        output_dir,
    )
    process_peak_allocated = max(process_peak_allocated, peak_allocated_mib())
    process_peak_reserved = max(process_peak_reserved, peak_reserved_mib())

    model_paths = sample_paths[:: max(1, len(sample_paths) // args.model_images)][
        : args.model_images
    ]
    if not model_paths:
        fail("no model-only images selected")
    gpu_data = build_gpu_data(cfg, model_paths, torch.device(GPU_DEVICE))
    model_only = run_model_only(args, model, gpu_data, output_dir)
    process_peak_allocated = max(process_peak_allocated, peak_allocated_mib())
    process_peak_reserved = max(process_peak_reserved, peak_reserved_mib())

    backbone_only = run_backbone_only(args, model, gpu_data, output_dir)
    process_peak_allocated = max(process_peak_allocated, peak_allocated_mib())
    process_peak_reserved = max(process_peak_reserved, peak_reserved_mib())

    result = {
        "schema": SCHEMA,
        "created_at": iso_now(),
        "started_at": started_at,
        "dry_run": bool(args.dry_run),
        "target": args.target,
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
        "notes": [
            "This benchmark does not recompute AP; it reuses the frozen checkpoints and configs.",
            "All numbers are FP32 with TF32 disabled on a single GPU.",
            "Official speed_test.py builds models through init_detector, which does not wrap fp16; the paper FPS is therefore effectively FP32. This protocol additionally disables TF32 and uses a 20-image cycle, so the numbers are comparable in precision but not identical in measurement boundary.",
            "Token keep ratios are measured under the shipped stochastic gumbel selection, not deterministic argmin.",
        ],
    }
    write_json(output_dir / "result.json", result)
    print(
        "[bench] completed target={} e2e_fps={:.3f} model_fps={:.3f} backbone_fps={:.3f}".format(
            args.target,
            e2e["pooled"]["fps"],
            model_only["pooled"]["fps"],
            backbone_only["pooled"]["fps"],
        ),
        flush=True,
    )
    if args.dry_run:
        print("BENCHMARK_DRY_RUN_PASS target={}".format(args.target), flush=True)
    else:
        print("BENCHMARK_PASS target={}".format(args.target), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # keep a machine-readable failure record
        traceback.print_exc()
        try:
            output_dir = pathlib.Path(sys.argv[sys.argv.index("--output") + 1])
        except Exception:
            output_dir = pathlib.Path("/tmp")
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            failure_path = output_dir / "failure.json"
            if failure_path.exists():
                failure_path = output_dir / "failure_traceback.json"
            write_json(
                failure_path,
                {
                    "schema": SCHEMA,
                    "created_at": iso_now(),
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "argv": sys.argv,
                },
            )
        except Exception:
            pass
        sys.exit(3)
