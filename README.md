# 基于掩码约束的 CycleGAN 跨域迁移

人工智能导论课程项目，包含马→斑马、苹果→橘子两个实例迁移实验。仓库包含代码、配置、数据集及掩码、模型权重、训练预览和测试结果。

## 方法

- Stage 1：普通 CycleGAN，作为基线。
- Stage 2：生成后按掩码合成，作为旧方案对照。
- Stage 3：RGB 与掩码共同输入生成器，瓶颈层进行掩码调制；结合背景约束、物体区域加权对抗损失及 alpha 辅助监督。

**当前 Stage 3 最终输出使用外部软化掩码合成 RGB 与原图，并非使用预测 alpha 合成。** 判别器与背景约束作用于原始生成 RGB；alpha 分支仍接受对齐和边缘辅助监督。背景保留部分来自显式合成，不能全部归因于模型学习。

## 环境

已使用 Python / PyTorch 2.6.0+cu124、torchvision 0.21.0+cu124、RTX 4060 Laptop 8GB 运行。训练配置为 128×128、batch size 1、50 epochs。

```bash
pip install -r requirements.txt
```

已有适配显卡的 PyTorch 时可直接复用环境，不必重复安装。以下命令均在仓库根目录执行。

## 数据与配置

| 实验 | 配置 | 数据 | 掩码 | 权重 |
| --- | --- | --- | --- | --- |
| 马→斑马 | configs/default.yaml | datasets/horse2zebra | datasets/horse2zebra_masks | checkpoints |
| 苹果→橘子 | configs/apple2orange.yaml | datasets/apple2orange | datasets/apple2orange_masks | checkpoints/apple2orange |

每个数据集包含 trainA、trainB、testA、testB。数据源：[CycleGAN datasets](https://efrosgans.eecs.berkeley.edu/cyclegan/datasets/)，原始数据的使用条件以数据提供方为准。

Mask R-CNN 类别号：马 19、斑马 24、苹果 53、橘子 55。仓库已包含提取的掩码；重新提取时运行：

```bash
python scripts/extract_masks.py --config configs/apple2orange.yaml
```

## 训练与测试

```bash
python scripts/train.py --config configs/apple2orange.yaml --stage 1
python scripts/train.py --config configs/apple2orange.yaml --stage 3
python scripts/test.py --config configs/apple2orange.yaml --stage 1 --ckpt checkpoints/apple2orange/stage1_latest.pth
python scripts/test.py --config configs/apple2orange.yaml --stage 3 --ckpt checkpoints/apple2orange/stage3_latest.pth
```

马→斑马使用 configs/default.yaml，权重路径相应改为 checkpoints/stage1_latest.pth 或 checkpoints/stage3_latest.pth。

Stage 3 结构与 Stage 1 不同，当前实验独立训练。`--resume` 仅恢复模型权重和轮数，不恢复优化器状态。重新训练会覆盖同名 latest 权重，请先备份已有实验。

训练脚本会在配置的 `result_dir/losses.csv` 中记录逐轮总损失和各损失项均值。测试脚本当前仅输出 A→B；可使用 `--out-dir` 指定独立输出目录。

### 背景损失消融：马→斑马

`configs/horse2zebra_ablation_bg0.yaml` 将 Stage 3 的 `lambda_bg` 设为 0，其余训练设置与 `configs/default.yaml` 相同。复现命令：

```bash
python scripts/train.py --config configs/horse2zebra_ablation_bg0.yaml --stage 3
python scripts/test.py --config configs/horse2zebra_ablation_bg0.yaml --stage 3 --ckpt checkpoints/horse2zebra_ablation_bg0/stage3_latest.pth --out-dir results/horse2zebra_ablation_bg0/test_stage3
```

本次消融完成 50 轮并输出 120 张测试图。测试 A 域有 13 张空掩码图，最终合成会原样保留这些图；其余 107 张有效掩码图均产生了变化。逐轮损失、曲线、权重和对比图保存在 `results/horse2zebra_ablation_bg0` 与 `checkpoints/horse2zebra_ablation_bg0`。

## 已完成实验与局限

截至 2026-12-10，两组任务均保存 Stage 1、Stage 3 权重及测试输出。苹果 Stage 3 完成 50 轮，输出 266 张测试图；马任务各有 120 张测试图，另完成马→斑马 `lambda_bg=0` 背景损失消融。

苹果 Stage 3 已出现橙色及橘皮、果肉样纹理，但仍存在苹果外形残留、网格伪影和颜色不均。苹果测试集有 21/266 张空掩码；空掩码会直接保留原图。训练预览每轮来自随机批次，不能作为同一图片的演化序列。

现有评估脚本中的背景 PSNR/SSIM 是替换前景后计算的全图指标，并非严格的掩码区域指标；fg_l1 仅反映变化幅度，不代表转换质量。

### 苹果→橘子：原图 / Stage 1 / Stage 3

![苹果对比](results/apple2orange/stage1_stage3_comparison.jpg)

### 马→斑马：原图 / Stage 1 / Stage 3

![马对比](results/stage1_stage3_comparison.jpg)

### 马→斑马：Stage 3 背景损失消融

![背景损失消融对比](results/horse2zebra_ablation_bg0/comparison.jpg)

历史进度检查图与最终结果可能来自不同轮次，最终对比请以上述文件为准。
