from __future__ import annotations

from pathlib import Path
from time import time

import torch
import torch.nn as nn

from data_loader import create_dataloaders
from model import build_model


def get_device() -> torch.device:
    """
    自动选择训练设备：
    - 优先使用 CUDA GPU（如果可用）
    - 其次尝试 Mac 上的 MPS（Apple 芯片加速）
    - 否则回退到 CPU
    """
    if torch.cuda.is_available():
        return torch.device("cuda")

    # Mac MPS 支持（Apple Silicon）
    mps_available = getattr(torch.backends, "mps", None)
    if mps_available is not None and torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def train(
    num_epochs: int = 8,
    learning_rate: float = 1e-4,
    batch_size: int = 32,
) -> None:
    """
    主训练函数：
    - 加载数据
    - 构建模型
    - 定义损失函数与优化器
    - 运行训练与验证循环
    - 保存验证集准确率最高的模型权重
    """
    device = get_device()
    print(f"使用设备: {device}")

    # 加载训练集与验证集 DataLoader（这里将 num_workers 设为 0，避免多进程带来的共享内存限制）
    train_loader, val_loader, _, class_names = create_dataloaders(
        batch_size=batch_size,
        num_workers=0,
    )
    num_classes = len(class_names)
    print(f"检测到的类别数: {num_classes}, 类别: {class_names}")

    # 构建模型并移动到目标设备
    model = build_model(num_classes=num_classes)
    model.to(device)

    # 定义损失函数（交叉熵）和优化器（Adam）
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_val_acc = 0.0
    project_root = Path(__file__).resolve().parent
    best_model_path = project_root / "best_model.pth"

    for epoch in range(1, num_epochs + 1):
        start_time = time()

        # ===== 训练阶段 =====
        model.train()
        running_loss = 0.0
        running_corrects = 0
        total_samples = 0

        for inputs, targets in train_loader:
            # 将数据移动到训练设备
            inputs = inputs.to(device)
            targets = targets.to(device)

            # 梯度清零
            optimizer.zero_grad()

            # 前向传播
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            # 反向传播与参数更新
            loss.backward()
            optimizer.step()

            # 统计训练损失与准确率
            batch_size_actual = targets.size(0)
            running_loss += loss.item() * batch_size_actual
            _, preds = torch.max(outputs, dim=1)
            running_corrects += (preds == targets).sum().item()
            total_samples += batch_size_actual

        train_loss = running_loss / total_samples
        train_acc = running_corrects / total_samples

        # ===== 验证阶段 =====
        model.eval()
        val_running_loss = 0.0
        val_running_corrects = 0
        val_total_samples = 0

        with torch.inference_mode():
            for inputs, targets in val_loader:
                inputs = inputs.to(device)
                targets = targets.to(device)

                outputs = model(inputs)
                loss = criterion(outputs, targets)

                batch_size_actual = targets.size(0)
                val_running_loss += loss.item() * batch_size_actual
                _, preds = torch.max(outputs, dim=1)
                val_running_corrects += (preds == targets).sum().item()
                val_total_samples += batch_size_actual

        val_loss = val_running_loss / val_total_samples
        val_acc = val_running_corrects / val_total_samples

        epoch_time = time() - start_time

        # 打印本轮训练与验证结果
        print(
            f"Epoch [{epoch}/{num_epochs}] "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f} | "
            f"Time: {epoch_time:.1f}s"
        )

        # 如果本轮验证集准确率为目前最佳，则保存模型权重
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print(f"验证集准确率提升为 {best_val_acc:.4f}，已保存当前最佳模型到: {best_model_path}")

    print(f"训练完成！最佳验证准确率: {best_val_acc:.4f}")


if __name__ == "__main__":
    # 可以根据需要调整 epoch 数量与学习率等超参数
    train(
        num_epochs=8,       # 训练轮数（可在 5~10 之间调整）
        learning_rate=1e-4,  # 初始学习率
        batch_size=32,
    )

