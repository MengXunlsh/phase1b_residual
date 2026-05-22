"""
残差 CNN — CIFAR-10 图像分类
"""
import torch.nn as nn


class ResidualBlock(nn.Module):
    """残差块：两层卷积 + skip connection"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(out_channels)

        # 如果输入/输出通道数不同，需要 1x1 卷积对齐
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

        self.relu = nn.ReLU()

    def forward(self, x):
        identity = self.shortcut(x)           # skip connection
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity                        # 残差相加
        out = self.relu(out)
        return out


class ResCNN(nn.Module):
    """三层残差块 + 全连接分类"""

    def __init__(self, num_classes=10):
        super().__init__()

        self.block1 = ResidualBlock(3, 32)      # 32x32 -> 32x32
        self.pool1  = nn.MaxPool2d(2, 2)         # -> 16x16

        self.block2 = ResidualBlock(32, 64)      # 16x16 -> 16x16
        self.pool2  = nn.MaxPool2d(2, 2)         # -> 8x8

        self.block3 = ResidualBlock(64, 128)     # 8x8 -> 8x8
        self.pool3  = nn.MaxPool2d(2, 2)         # -> 4x4

        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool1(self.block1(x))
        x = self.pool2(self.block2(x))
        x = self.pool3(self.block3(x))

        x = self.dropout(x)
        x = x.view(-1, 128 * 4 * 4)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x
