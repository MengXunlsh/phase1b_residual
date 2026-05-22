# 残差 CNN — CIFAR-10 图像分类

在自建 CNN 的基础上加入残差连接（skip connection），其余组件（数据加载、训练流程、可视化）与 Phase 1b 保持一致，控制变量对比网络结构的影响。

## 技术栈

- Python 3.12+
- PyTorch + torchvision
- matplotlib

## 快速开始

```bash
pip install torch torchvision matplotlib
python main.py
```

首次运行自动复用 Phase 1b 已下载的 CIFAR-10 数据集。

## 项目结构

```
phase1b_residual/
  README.md              项目说明
  main.py                 训练入口
  src/
    model.py              模型定义 (ResidualBlock + ResCNN)
    data.py               数据加载（复用 1b 数据）
    train.py              训练循环 + checkpoint 保存
    utils.py              可视化工具
  data/
  models/
```

## 网络结构

与 1b 同样的三层结构，每层改为残差块：

```
ResidualBlock(3,32)   -> MaxPool(2)  # 32x32 -> 16x16
ResidualBlock(32,64)  -> MaxPool(2)  # 16x16 -> 8x8
ResidualBlock(64,128) -> MaxPool(2)  # 8x8  -> 4x4
Dropout -> FC(2048,256) -> ReLU -> Dropout -> FC(256,10)
```

每个 ResidualBlock 内部：

```
x -> Conv+BN+ReLU -> Conv+BN -> + -> ReLU -> out
     \________________________/
           skip connection
       (1x1 conv 对齐通道数)
```

## 备注

自建 CNN 架构加入残差连接，验证 skip connection 对收敛速度和准确率的影响。训练超参与标准 CNN 一致以供控制变量对比。
