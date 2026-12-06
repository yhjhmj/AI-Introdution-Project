> 历史说明：部分实现描述已过时，请以根目录 README.md 和代码为准。

# Mask-Guided CycleGAN

实例级无配对迁移。Stage 1 是普通 CycleGAN，Stage 2 是生成后按掩码贴回背景，Stage 3 让生成器看到掩码并自己预测融合区域。

Stage 3 相对硬拼接多了三件事：掩码和图像一起输入，并在瓶颈层调制特征；网络预测 alpha，掩码只用来监督 alpha；背景 L1 打在生成器的 RGB 输出上，对抗损失按物体区域加权。

## 数据

目录保持 CycleGAN 格式：trainA、trainB、testA、testB。

- 马到斑马：configs/default.yaml，类别号 19 和 24
- 苹果到橘子：configs/apple2orange.yaml，类别号 53 和 55

把数据放在配置里的 data_root。torchvision Mask R-CNN 的类别号里，18 是狗，不是马。

## 运行

    pip install -r requirements.txt
    python scripts/extract_masks.py --config configs/apple2orange.yaml
    python scripts/train.py --config configs/apple2orange.yaml --stage 1
    python scripts/train.py --config configs/apple2orange.yaml --stage 3
    python scripts/test.py --config configs/apple2orange.yaml --stage 3 --ckpt checkpoints/apple2orange/stage3_latest.pth
    python scripts/eval.py --config configs/apple2orange.yaml --pred_dir results/apple2orange/test

Stage 2 只作为旧方案对照，不能从 Stage 1 的权重接着训练 Stage 3。评估输出背景 PSNR、SSIM、L1，以及物体区域的 fg_l1。背景 L1 越低越好，fg_l1 越高说明物体变化越大。
