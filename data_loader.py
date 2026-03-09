from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ImageNet 标准归一化参数
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _find_dataset_root(data_dir: Path) -> Path:
    """
    在项目的 data 目录下自动寻找包含 train/val/test 三个子目录的根路径。

    这样可以避免写死版本号（例如 data/2/...），
    当数据版本或下载路径变化时仍能自动适配。
    """
    if not data_dir.exists():
        raise RuntimeError(f"data 目录不存在，请先运行 download_data.py 下载数据: {data_dir}")

    candidates = []
    for p in data_dir.rglob("*"):
        if not p.is_dir():
            continue
        # 收集该目录下所有子目录名称
        subdirs = {child.name for child in p.iterdir() if child.is_dir()}
        # 判断是否同时包含 train / val / test 三个子目录
        if {"train", "val", "test"}.issubset(subdirs):
            candidates.append(p)

    if not candidates:
        raise RuntimeError(
            "未在 data 目录下找到同时包含 train/val/test 的数据根目录，"
            "请确认数据是否已正确下载并解压。"
        )

    # 一般选路径最短的作为“最上层”的数据根目录
    candidates.sort(key=lambda p: len(str(p)))
    return candidates[0]


def get_transforms() -> Tuple[transforms.Compose, transforms.Compose, transforms.Compose]:
    """
    定义训练 / 验证 / 测试 集的图像预处理与数据增强策略。

    - 统一 Resize 到 224x224 像素
    - 转为 Tensor
    - 使用 ImageNet 均值和方差进行标准化
    - 仅在训练集上加入适合胸部 X 光片的小幅度数据增强
    """
    # 训练集数据增强（不使用水平翻转，避免改变左右结构）
    train_transform = transforms.Compose(
        [
            # 统一缩放到 224x224
            transforms.Resize((224, 224)),
            # 小角度随机旋转（例如 ±10 度）
            transforms.RandomRotation(degrees=10),
            # 轻微仿射变换：缩放和位移（不改变角度）
            transforms.RandomAffine(
                degrees=0,
                translate=(0.02, 0.02),  # 最多 2% 的平移
                scale=(0.95, 1.05),  # 5% 以内的缩放
            ),
            # 转为张量，并将像素值从 [0,255] 映射到 [0,1]
            transforms.ToTensor(),
            # 使用 ImageNet 标准均值和方差进行归一化
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    # 验证集与测试集只做确定性的预处理，不做随机增强
    eval_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    # 验证集和测试集使用同一套 transform
    return train_transform, eval_transform, eval_transform


def create_dataloaders(
    batch_size: int = 32,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    """
    构建训练 / 验证 / 测试集的 Dataset 与 DataLoader。

    返回
    ----
    train_loader : 训练集 DataLoader
    val_loader   : 验证集 DataLoader
    test_loader  : 测试集 DataLoader
    class_names  : 类别名称列表（例如 ["NORMAL", "PNEUMONIA"]）
    """
    project_root = Path(__file__).resolve().parent
    data_dir = project_root / "data"

    # 自动寻找数据根目录，例如 data/2/chest_xray/chest_xray
    dataset_root = _find_dataset_root(data_dir)

    train_transform, val_transform, test_transform = get_transforms()

    # 使用 ImageFolder 根据目录结构加载数据
    train_dataset = datasets.ImageFolder(root=dataset_root / "train", transform=train_transform)
    val_dataset = datasets.ImageFolder(root=dataset_root / "val", transform=val_transform)
    test_dataset = datasets.ImageFolder(root=dataset_root / "test", transform=test_transform)

    # 记录类别名称，保持与 ImageFolder 中的顺序一致
    class_names = train_dataset.classes

    # 构建 DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,  # 训练集打乱
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,  # 验证集不需要打乱
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,  # 测试集不需要打乱
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader, test_loader, class_names


__all__ = ["create_dataloaders", "get_transforms"]

