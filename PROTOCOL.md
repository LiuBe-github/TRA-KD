# Experimental protocol

[Overview](README.md) · [中文指南](README.zh-CN.md)

## Conversion schedule

The teacher and student initialization share the same COCO-trained dense checkpoint. The percentages describe the **conversion** stage. The dense initialization has already seen COCO training data. These splits do not measure learning from scratch with limited labels.

| COCO train subset | Sampled | After dataset filtering | Epochs | Budget | Training seeds per primary method |
| --- | ---: | ---: | ---: | ---: | --- |
| 1% | 1,183 | 1,172 | 12 | 50 | 0, 1, 2 |
| 1% | 1,183 | 1,172 | 12 | 35 | 0 |
| 1% | 1,183 | 1,172 | 12 | 70 | 0 |
| 10% | 11,829 | 11,732 | 6 | 50 | 0, 1 |

The split seed is always zero. Image IDs are sorted before sampling without replacement. The training seed changes initialization, sampling and model randomness. The reference uses one image per step, zero loader workers, AdamW, initial LR $10^{-5}$, weight decay $10^{-6}$ with upstream parameter exceptions, 500 linear warmup iterations and a tenfold LR reduction at epoch index 4. The detector objective already includes SViT's ratio term.

| Budget label | Selectors 1–3 | 4–6 | 7–9 |
| --- | ---: | ---: | ---: |
| 35 | 0.6000 | 0.3600 | 0.2160 |
| 50 | 0.7000 | 0.4900 | 0.3430 |
| 70 | 0.8400 | 0.7056 | 0.5927 |

The labels name nominal schedules. Measure actual keep ratios and runtime for each checkpoint. Matching soft targets does not guarantee a particular hard mask or FLOP count.

## Feature objective

For each FPN level $k$, standardize each channel over its spatial dimensions using population standard deviation plus $10^{-6}$. The per-location discrepancy is

$$
e_k(u)=\frac{1}{2C}\sum_c \left(\widehat S_{kc}(u)-\widehat T_{kc}(u)\right)^2.
$$

The retention map $R$ averages the nine detached hard selector outputs on the stride-16 grid. For each level use bilinear resizing with unaligned corners. Let $a_k$ be the channel mean of the absolute teacher feature and $\bar a_k$ its spatial mean.

$$
D_k=\operatorname{clip}(1-\operatorname{resize}(R),0,1),\qquad
w_k=(1+\beta D_k)\operatorname{clip}\left(\frac{a_k}{\max(\bar a_k,10^{-6})},0.5,2.5\right).
$$

Project the ground-truth boxes onto that level. Inside their union take the largest reciprocal projected area of any covering box. Multiply this foreground factor by $w_k$. On the complement use $w_k$ alone. Compute a normalized weighted mean of $e_k$ in each region and combine foreground and background with weights 0.6 and 0.4. If either region is empty, take a global weighted mean using $w_k$. Average the level losses equally.

| Method flag | Training loss added to the detector |
| --- | --- |
| **nokd** | None |
| **pkd** | Twice the mean standardized discrepancy |
| **fgd** | Twice the spatial and channel attention baseline with temperature 0.5, foreground inverse area and background separation |
| **tra_mask_only** | Twice the retention-weighted feature objective with $\beta=1.5$ |
| **tra_full** | TRA-Mask plus 0.08 times mean Bernoulli KL from teacher-derived targets to student gate probabilities |

TRA-Full starts from teacher P4 channel RMS normalized by its spatial mean. It adds 0.75 times the square root of the inverse-area map normalized over foreground. A scalar offset per selector is found by bisection so a sigmoid at temperature 0.7 has approximately the requested mean. Only the gate prediction receives gradients from this KL term. The targets use annotations during training only.

### Additional comparisons

The screening suite uses seeds 0 and 1 on the 1% split at budget 50. Each loss has coefficient 1. **raw** uses plain feature MSE. **static** weights locations by projected box area and **dynamic** by detached squared error. **fixed** mixes these masks equally. **annealed** changes the static fraction linearly from 1 to 0 over the epochs. See [losses.py](losses.py) for clipping and normalization. Treat this as a separate comparison because the feature objectives and coefficients differ from the primary suite.

The optional controls change only TRA-Mask at 1%, budget 50 with seeds 0, 1, 2. **beta0** disables retention modulation while retaining saliency and region weighting. **shuffle** permutes the drop map separately inside foreground and background per level with an independent random generator. **last** uses only the ninth selector. The final-selector control is inspired by DynamicViT and uses this detector throughout. Permutation can also change how drop frequency correlates with saliency and object area. For a transfer check run each flag separately with `--subset 10 --budget 50` for seeds 0 and 1. These switches do not establish a measured effect.

## Outputs and interpretation

For the default run, inspect the following files below `runs/1pct_50_tra_mask_only_s0/`.

| Relative path | Contents |
| --- | --- |
| `train/run.log` | Optimization diagnostics |
| `train/run/epoch_12.pth` | Final student and optimizer state, epoch 6 for the 10% split |
| `train/summary.json` | Recipe, input digests, checkpoint digest and reload checks |
| `train/inference.py` | Generated config with matching selector targets |
| `eval/provenance.json` | Checkpoint and training evidence locked before evaluation |
| `eval/eval_seed{0,1,2}/eval.log` | Separate full validation logs |
| `eval/summary.json` | Twelve AP metrics for each route seed and their means |
| `fp32_bench/result.json` | Optional timing, protocol, memory and token measurements |

`python summarize.py runs` writes `runs/aggregate.json`. Each checkpoint contributes the mean of route seeds 0, 1 and 2. The raw metrics are fractions. Reported AP is multiplied by 100. The fixed-checkpoint population SD describes routing variation. The aggregate sample SD is computed across training seeds and is undefined for a single seed. Paired differences subtract PKD on the intersection of training seeds. Repeated routing cannot increase the independent training sample count.

The timing scripts use batch one with TF32 off and three repeats. End-to-end timing includes image loading, preprocessing, transfer, inference and postprocessing for 200 sampled images after warmup. The model and backbone scopes cycle over 20 preprocessed inputs for 200 timed iterations per repeat. The study uses pooled throughput for model and backbone. For end-to-end measurements, `e2e_fps` is the arithmetic mean of three repeat FPS values. The additional `e2e_pooled_fps` divides total image count by total elapsed time. The measured macro keep ratio is reported as `keep_percent`. Each metric is averaged across available training seeds. Keep these scopes separate. For an optional upstream anchor, run the following from the repository root with the corresponding weights in `SViT/pretrained/`.

~~~bash
PYTHONPATH="$PWD/SViT:$PWD/SViT/ops" python benchmark_svit_fp32.py \
  --repo "$PWD/SViT" --coco-root "$PWD/data/coco" \
  --target dense --output runs/anchor_dense
~~~

For the upstream sparse anchor use `--target sparse --output runs/anchor_sparse` with [svit-adapter-t-0.5x.pth](https://drive.google.com/file/d/1jpslNG16YBLe6h7E1_ZYmCSxYG86Euup/view?usp=drive_link). Anchor timing uses a different checkpoint from the converted students.

The 24-batch diagnostic compares candidate masks at initialization. Spatial shares partition weighted feature error. Parameter gradients are measured separately. These candidate masks differ from the final standardized TRA loss and cannot establish a causal accuracy gain.
