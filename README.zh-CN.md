# TRA-KD 中文复现指南

[English](README.md) · [实验协议与公式](PROTOCOL.md) · [Apache-2.0](LICENSE)

TRA-KD 研究怎样把稠密检测器的知识迁移给会跳过部分图像 token 的稀疏学生。教师为 ViT-Adapter-T，学生为 SViT-Adapter-T，两者使用 Mask R-CNN，评测同时覆盖目标检测和实例分割。

**TRA-Mask** 读取九个选择器的实际保留掩码，在多尺度特征上提高经常跳过的区域的蒸馏权重，并分别归一化前景和背景。**TRA-Full** 再用教师特征和训练标注生成软目标，监督选择器的保留概率。推理只使用训练完成的稀疏学生。

## 先在 CPU 上检查

在已安装 PyTorch 和 NumPy 的环境中运行以下命令。查看计划只需 Python 标准库。

~~~bash
git clone https://github.com/LiuBe-github/TRA-KD.git
cd TRA-KD
python -m unittest -v
python run.py plan --suite main
~~~

测试包括损失和梯度、空前景、掩码打乱、种子统计、评测日志解析、权重被改动和评测中断等情况。计划命令只打印命令行。完整训练和推理需要下方 GPU 环境。公开整理版尚需在该环境完成一次从安装到测速的全流程复跑。

## 在 GPU 上复现

参考环境为 Linux x86-64、单张 RTX 3090 24 GB、CUDA Toolkit 11.3、匹配的驱动和编译器。需要 Git、Conda 和可用的 nvcc。请在仓库根目录执行。

~~~bash
conda create -n tra-kd python=3.8.20 pip -y
conda activate tra-kd
export CUDA_HOME=/usr/local/cuda-11.3
export CUDA_VISIBLE_DEVICES=0
bash setup.sh
~~~

安装脚本会固定 [SViT 源码版本](https://github.com/uzh-rpg/svit/tree/d2472c13e667f4ef4c098898faec2e6cbe6c8e01)，安装 PyTorch 1.12.1、MMCV-full 1.7.0 和 MMDetection 2.28.1 等依赖，编译可变形注意力扩展，检查导入并执行 CPU 单测。

下载上游的 [ViT-Adapter-T 稠密权重](https://drive.google.com/file/d/1CjCTDauTXUc-FauAvqtc7aitFo4GfK_z/view?usp=drive_link) 和 [COCO 2017](https://cocodataset.org/#download) 原始数据，按下面的路径存放。只加载可信来源的模型文件。

~~~text
SViT/pretrained/vit-adapter-t-3x.pth
data/coco/annotations/instances_train2017.json
data/coco/annotations/instances_val2017.json
data/coco/train2017/
data/coco/val2017/
~~~

~~~bash
python prepare.py data/coco --subset 1 10
python run.py smoke --method tra_full
python run.py all --method tra_mask_only --subset 1 --budget 50 --seed 0
python run.py bench --method tra_mask_only --subset 1 --budget 50 --seed 0
python summarize.py runs
~~~

1. `prepare.py` 按固定种子生成训练子集，校验标注哈希并检查图像路径。仅复现 1% 时可用 `--subset 1`。
2. `smoke` 执行两步训练，验证梯度和权重重载。产物保存在独立目录，不参与 AP 统计。
3. `all` 只训练指定的一组模型，然后依次用三个推理种子评测完整的 5,000 张 val2017。可拆成 `train` 和 `eval`。
4. `bench` 单独测量 FP32 端到端、模型和骨干网络速度。请独占一张 GPU。其他显卡可使用 `--allow-any-gpu`，结果按设备分开保存。
5. 汇总结果写入 `runs/aggregate.json`。先对同一权重的三次推理求均值，再按独立训练种子计算均值和样本标准差。与 PKD 的差值只在双方共有的训练种子上配对计算。单种子结果没有样本标准差。

默认输出目录是 `runs/1pct_50_tra_mask_only_s0/`。如果评测中断，保留原训练目录，执行下面的命令。通过校验的日志可复用，失败日志会另存。

~~~bash
python run.py eval --method tra_mask_only --subset 1 --budget 50 --seed 0
~~~

如果训练中断，先查看 `train/run.log`，再通过 `--output` 指定新目录重新训练。训练、评测和测速须使用相同的数据、参数和工作路径。可通过 `--svit`、`--coco` 修改路径。

论文测速口径中，模型与骨干使用合并吞吐量，端到端采用三轮 FPS 的算术平均值 `e2e_fps`。同时保留总图像数除以总耗时的 `e2e_pooled_fps` 供对照。`keep_percent` 表示实测宏平均保留率的百分数。

## 实验范围

| 入口 | 内容 | 训练任务 |
| --- | --- | ---: |
| `plan --suite main` | No-KD、PKD、FGD-adapt、TRA-Mask、TRA-Full，四种配置 | 35 |
| `plan --suite screen` | 原始特征、静态、动态、固定混合、退火混合 | 10 |
| `plan --suite controls` | 关闭保留补偿、分区内打乱、只取最后一个选择器 | 9 |

~~~bash
python run.py plan --suite all
python run.py plan --suite controls
python run.py diagnose --seed 0
~~~

`plan --suite all` 仅覆盖前两行。三项可选消融各提供三个训练种子，代码可用于补实验，未据此报告效果。`diagnose` 用初始化时的同一批 24 个样本分析候选损失，分别记录参数梯度和空间损失占比。该诊断不能直接证明最终方法的精度收益。

1% 和 10% 指稀疏转换阶段使用的数据量。稠密初始权重已在 COCO 上训练。预算标签 35、50、70 对应三套逐层保留目标，实际硬路由比例需要测量。FGD-adapt 使用注意力和前背景加权，省略原版 FGD 的全局关系模块。

本仓库按 [Apache-2.0](LICENSE) 发布研究代码，不分发数据、模型权重、私有运行日志或未发表的数值结果。外部代码、权重和数据各自遵循其原有条款。引用时请记录所用提交版本并致谢[上游项目及相关工作](README.md#attribution-and-license)。
