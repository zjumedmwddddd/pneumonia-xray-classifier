from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def build_model(num_classes: int = 2) -> nn.Module:
    """
    构建用于二分类（正常 vs 肺炎）的 ResNet18 模型。

    - 加载 torchvision 提供的预训练 ResNet18（基于 ImageNet）
    - 将最后一层全连接层的输出维度修改为 num_classes
    """
    # 加载预训练 ResNet18 模型（使用官方默认权重）
    model = resnet18(weights=ResNet18_Weights.DEFAULT)

    # 获取原始全连接层的输入特征维度
    in_features = model.fc.in_features

    # 替换最后一层全连接层，将输出维度改为 num_classes（本项目为 2 类）
    model.fc = nn.Linear(in_features, num_classes)

    return model


if __name__ == "__main__":
    # 简单自测：构造一个形状为 [1, 3, 224, 224] 的随机张量输入模型
    dummy_input = torch.randn(1, 3, 224, 224)

    model = build_model(num_classes=2)
    model.eval()

    with torch.inference_mode():
        output = model(dummy_input)

    print("模型输出张量形状:", output.shape)
