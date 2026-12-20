# TRA-KD

**Token-Retention-Aware Knowledge Distillation for Sparse Object Detection and Instance Segmentation**

[中文复现指南](README.zh-CN.md) · [Protocol and method details](PROTOCOL.md) · [License](LICENSE) · [Citation](CITATION.cff)

TRA-KD trains a sparse **SViT-Adapter-T + Mask R-CNN** student from a dense ViT-Adapter-T detector. Nine sampled token masks tell the feature loss where the student skipped computation. TRA-Mask uses that signal to weight feature errors. TRA-Full also aligns the selector probabilities with teacher and ground-truth saliency during training. Inference uses the original sparse detector without the teacher.

This code release covers conversion training, three-seed COCO evaluation, diagnostics, and FP32 timing. It contains no COCO images, pretrained or trained weights, private logs, or unpublished measurements. The CPU tests exercise the losses and evaluation pipeline. The packaged CUDA workflow still needs a fresh end-to-end run on the reference stack.

## Try it without a GPU

Use an environment with Python 3.8 or newer, PyTorch and NumPy. The experiment planner itself uses only the standard library.

~~~bash
git clone https://github.com/LiuBe-github/TRA-KD.git
cd TRA-KD
python -m unittest -v
python run.py plan --suite main
~~~

The planner prints commands. It starts no jobs. The [tests](test_release.py) include a small differentiable feature pyramid, selector KL gradients, a synthetic checkpoint and negative cases for corrupted logs.

## Reproduce one run

### 1. Build the detector environment

The reference stack uses Linux x86-64, one RTX 3090 with 24 GB, CPython 3.8.20, CUDA **toolkit** 11.3 with a compatible host compiler such as GCC 9, and an NVIDIA driver. Use a clean environment with Git, Bash and Conda. The historical package versions are for experiment reproduction.

~~~bash
conda create -n tra-kd python=3.8.20 pip -y
conda activate tra-kd
export CUDA_HOME=/usr/local/cuda-11.3
export CUDA_VISIBLE_DEVICES=0
bash setup.sh
~~~

[setup.sh](setup.sh) checks out [SViT at d2472c1](https://github.com/uzh-rpg/svit/tree/d2472c13e667f4ef4c098898faec2e6cbe6c8e01), installs PyTorch 1.12.1+cu113, MMCV-full 1.7.0, MMDetection 2.28.1 and the [remaining dependencies](requirements.txt), then builds deformable attention in place. Run commands from this repository root. An existing SViT checkout must match the pinned revision.

### 2. Supply the original inputs

Download the [dense ViT-Adapter-T checkpoint](https://drive.google.com/file/d/1CjCTDauTXUc-FauAvqtc7aitFo4GfK_z/view?usp=drive_link) from the [SViT model zoo](https://github.com/uzh-rpg/svit). The same weights initialize the matching student parameters and frozen teacher. Use original [COCO 2017](https://cocodataset.org/#download) images and instance annotations.

~~~text
SViT/pretrained/vit-adapter-t-3x.pth
data/coco/
├── annotations/
│   ├── instances_train2017.json
│   └── instances_val2017.json
├── train2017/
└── val2017/
~~~

~~~bash
python prepare.py data/coco --subset 1
# To prepare both splits, run the following instead
python prepare.py data/coco --subset 1 10
~~~

[prepare.py](prepare.py) selects images from the full annotations, keeps their instances, checks hashes and verifies image paths. It never copies images. For existing split files the hashes must match. Use original JSON files, since even reformatting changes the digest. The runner checks the dense checkpoint hash before training. Load only trusted checkpoints.

### 3. Test, train, evaluate and time

~~~bash
python run.py smoke --method tra_full
python run.py all --method tra_mask_only --subset 1 --budget 50 --seed 0
python run.py bench --method tra_mask_only --subset 1 --budget 50 --seed 0
python summarize.py runs
~~~

- `smoke` runs two optimization steps, checks selector gradients and reloads the saved state. Its checkpoint is excluded from accuracy evaluation.
- `all` trains **one** model, then runs three sequential evaluations of that checkpoint on all 5,000 validation images. `train` and `eval` are also available separately.
- `bench` times the same checkpoint separately. Use an idle GPU. `--allow-any-gpu` relaxes the device check for exploratory timing. Keep different devices in separate output roots.
- `summarize.py` checks logs against evaluation records, aggregates training seeds, and calculates differences on seeds shared with PKD. It reports the number of available runs for each metric. Check coverage against the plan before reporting results.

The defaults are `--svit SViT --coco data/coco --output runs`. Use consistent paths across stages. Training refuses to overwrite an existing run. If evaluation was interrupted, use the **same** arguments with `eval`. Valid logs are reused and failed logs are preserved. If training failed, inspect `train/run.log` and choose another output root to restart. Keep one active job per GPU.

## Experiments

| Suite | Scope | Training runs |
| --- | --- | ---: |
| `main` | No-KD, PKD, FGD-adapt, TRA-Mask, TRA-Full across four settings | 35 |
| `screen` | Five raw and masked feature baselines at 1%, budget 50 | 10 |
| `all` | Main and screening suites | 45 |
| `controls` | Optional beta-zero, spatial shuffle and final-selector ablations | 9 |

~~~bash
python run.py plan --suite all > commands.sh
python run.py plan --suite controls
python run.py diagnose --seed 0
~~~

Review the generated commands before using `bash -e commands.sh` on a dedicated GPU. They include training and evaluation only. The optional controls are experiments to run separately. The diagnostic command measures candidate losses on 24 shared batches without an optimizer update. See [PROTOCOL.md](PROTOCOL.md) for the exact targets, seeds, units and limitations.

## Source guide

| File | Responsibility |
| --- | --- |
| [run.py](run.py), [prepare.py](prepare.py) | Recipes, planning, data checks and serial process launch |
| [detector.py](detector.py), [train.py](train.py) | Initialization, hooks, optimization and strict reload |
| [losses.py](losses.py) | PyTorch feature objectives, retention maps and selector supervision |
| [seeded_eval.py](seeded_eval.py), [verify.py](verify.py) | Seeded upstream inference, evidence checks and AP extraction |
| [summarize.py](summarize.py) | Per-checkpoint means, training-seed variation and paired comparisons |
| [diagnostics.py](diagnostics.py) | Common-batch gradient and spatial loss measurements |
| [benchmark_post_train_fp32.py](benchmark_post_train_fp32.py), [benchmark_svit_fp32.py](benchmark_svit_fp32.py) | Trained and upstream checkpoint timing |

## Attribution and license

The code in this repository is released under [Apache-2.0](LICENSE). SViT is installed separately. Its code, model weights, COCO data and other external resources retain their respective terms. Cite the exact code revision you use and the underlying methods. [CITATION.cff](CITATION.cff) describes the software.

This work builds on [SViT](https://arxiv.org/abs/2306.07050), ViT-Adapter, Mask R-CNN and [MMDetection](https://github.com/open-mmlab/mmdetection). The feature baselines draw on *PKD: General Distillation Framework for Object Detectors via Pearson Correlation Coefficient* and *Focal and Global Knowledge Distillation for Detectors*. FGD-adapt implements a specified feature-only variant. It omits the original global relation module.
