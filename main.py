"""
残差 CNN — CIFAR-10 图像分类
"""
import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from src.model import ResCNN
from src.data  import get_dataloaders, CLASSES
from src.train import run_training, save_metrics
from src.utils import plot_curves, plot_predictions

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE, "data")
MODEL_DIR = os.path.join(BASE, "models")

os.makedirs(MODEL_DIR, exist_ok=True)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")

    # 加载数据
    print("\n加载 CIFAR-10 数据...")
    train_loader, test_loader, n_train, n_test = get_dataloaders(DATA_DIR)
    print(f"  训练集: {n_train} 张, 测试集: {n_test} 张")

    # 创建残差网络
    model = ResCNN(num_classes=10)
    print(f"\n网络: 残差 CNN")
    print(f"  参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 训练
    print("\n开始训练...")
    train_losses, test_accs = run_training(
        model, train_loader, test_loader,
        epochs=20, lr=0.001, device=device,
        model_dir=MODEL_DIR, checkpoint_every=5
    )

    # 保存模型和指标
    torch.save(model.state_dict(),
               os.path.join(MODEL_DIR, "residual_cnn.pth"))
    save_metrics(train_losses, test_accs,
                 os.path.join(MODEL_DIR, "metrics.json"))
    print(f"\n训练完成，最终准确率: {test_accs[-1]:.2f}%")

    # 可视化
    print("\n生成可视化图表...")
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.4914, 0.4822, 0.4465),
                             std=(0.2470, 0.2435, 0.2616))
    ])
    test_data = datasets.CIFAR10(
        root=DATA_DIR, train=False, download=False, transform=test_transform
    )

    plot_curves(train_losses, test_accs,
                os.path.join(MODEL_DIR, "loss_acc_curve.png"))
    print("  已保存: models/loss_acc_curve.png")

    plot_predictions(model, test_data, CLASSES,
                     os.path.join(MODEL_DIR, "predictions.png"),
                     device=device)
    print("  已保存: models/predictions.png")

    print("\n全部完成!")


if __name__ == "__main__":
    main()
