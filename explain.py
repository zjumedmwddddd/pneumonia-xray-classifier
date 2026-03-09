from __future__ import annotations

from pathlib import Path
import random

import matplotlib

# 使用无界面的 Agg 后端，将图像保存为文件
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from data_loader import create_dataloaders  # noqa: E402
from model import build_model  # noqa: E402


def get_device() -> torch.device:
    """
    与训练和评估脚本保持一致的设备选择逻辑：
    - CUDA > MPS > CPU
    """
    if torch.cuda.is_available():
        return torch.device("cuda")

    mps_available = getattr(torch.backends, "mps", None)
    if mps_available is not None and torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def load_trained_model(device: torch.device) -> torch.nn.Module:
    """
    加载训练好的最佳模型权重，并移动到指定设备。
    """
    project_root = Path(__file__).resolve().parent
    best_model_path = project_root / "best_model.pth"
    if not best_model_path.exists():
        raise FileNotFoundError(f"未找到 best_model.pth，请先运行 train.py: {best_model_path}")

    # 获取类别信息以确定 num_classes
    _, _, _, class_names = create_dataloaders(batch_size=32, num_workers=0)
    num_classes = len(class_names)

    model = build_model(num_classes=num_classes)
    state_dict = torch.load(best_model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model


def select_random_pneumonia_images(num_images: int = 3) -> tuple[list[Path], list[int], list[str]]:
    """
    从测试集中随机选择若干张肺炎（PNEUMONIA）图像。

    返回
    ----
    image_paths : 每张图像的路径列表
    indices     : 在 test_dataset 中的索引列表
    class_names : 类别名称列表（用于后续展示）
    """
    _, _, test_loader, class_names = create_dataloaders(batch_size=32, num_workers=0)
    test_dataset = test_loader.dataset

    if "PNEUMONIA" not in class_names:
        raise ValueError(f"类别列表中未找到 'PNEUMONIA'，当前类别为: {class_names}")

    pneumonia_index = class_names.index("PNEUMONIA")

    # ImageFolder 中，imgs 属性保存了 (path, label) 对
    pneumonia_indices = [i for i, (_, label) in enumerate(test_dataset.imgs) if label == pneumonia_index]

    if len(pneumonia_indices) == 0:
        raise RuntimeError("测试集中找不到任何 PNEUMONIA 图像。")

    # 随机抽取指定数量的索引（如果数量不足，则取全部）
    num_images = min(num_images, len(pneumonia_indices))
    selected_indices = random.sample(pneumonia_indices, k=num_images)

    image_paths = [Path(test_dataset.imgs[i][0]) for i in selected_indices]
    return image_paths, selected_indices, class_names


def preprocess_for_model(image_path: Path, device: torch.device) -> torch.Tensor:
    """
    对输入图像进行与测试集相同的预处理：
    - Resize 到 224x224
    - 转为 Tensor
    - 使用 ImageNet 均值和方差进行归一化

    返回形状为 [1, 3, 224, 224] 的张量。
    """
    from torchvision import transforms

    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )

    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0)  # [1, 3, 224, 224]
    return tensor.to(device)


def load_original_image(image_path: Path) -> np.ndarray:
    """
    加载原始图像并缩放到 224x224，转换为 [0, 1] 范围的 numpy 数组，形状为 (H, W, 3)。

    这里保持灰度风格，但为了叠加彩色热力图，将其复制到三个通道。
    """
    img = Image.open(image_path).convert("L")  # 灰度
    img = img.resize((224, 224))
    img_np = np.array(img).astype(np.float32) / 255.0  # [0,1]
    # 扩展为 3 通道 (H, W, 3)
    img_np = np.stack([img_np, img_np, img_np], axis=-1)
    return img_np


def compute_gradcam(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_layer: torch.nn.Module,
    target_class: int,
) -> np.ndarray:
    """
    手工实现 Grad-CAM：
    - 使用前向钩子记录目标层的激活
    - 使用反向钩子记录目标层的梯度
    - 计算通道权重并生成热力图

    返回值为归一化到 [0,1] 的二维 numpy 数组，形状 (H, W)。
    """
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def forward_hook(module, inp, output):
        activations.append(output.detach())

    def backward_hook(module, grad_input, grad_output):
        # grad_output 是该层输出的梯度，取第 0 个元素
        gradients.append(grad_output[0].detach())

    handle_fwd = target_layer.register_forward_hook(forward_hook)
    handle_bwd = target_layer.register_full_backward_hook(backward_hook)

    try:
        model.zero_grad()
        output = model(input_tensor)  # [1, num_classes]

        # 取目标类别的 logit 作为标量
        score = output[0, target_class]
        score.backward()

        # 取出保存的激活与梯度，形状均为 [1, C, H, W]
        activation = activations[0][0]  # [C, H, W]
        gradient = gradients[0][0]  # [C, H, W]

        # 通道权重：对梯度在空间维度上做全局平均
        weights = gradient.mean(dim=(1, 2))  # [C]

        # 线性加权求和得到 CAM
        cam = (weights[:, None, None] * activation).sum(dim=0)  # [H, W]

        # ReLU 去除负值
        cam = torch.relu(cam)

        # 归一化到 [0, 1]
        if cam.max() > 0:
            cam = cam / cam.max()

        cam_np = cam.cpu().numpy()
    finally:
        # 确保钩子被移除，避免内存泄漏
        handle_fwd.remove()
        handle_bwd.remove()

    return cam_np


def overlay_heatmap_on_image(rgb_img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """
    将归一化的热力图叠加到原始图像上：
    - 使用 jet 色彩图谱将 heatmap 映射为彩色
    - 与原图按比例混合
    """
    # 将较小的 CAM 尺寸插值到与原图相同大小
    from skimage.transform import resize

    heatmap_resized = resize(
        heatmap,
        (rgb_img.shape[0], rgb_img.shape[1]),
        order=1,
        mode="reflect",
        anti_aliasing=True,
    )

    cmap = plt.get_cmap("jet")
    heatmap_color = cmap(heatmap_resized)[..., :3]  # (H, W, 3), [0,1]

    # 叠加：alpha 控制热力图透明度
    overlay = heatmap_color * alpha + rgb_img * (1 - alpha)
    overlay = np.clip(overlay, 0.0, 1.0)
    return overlay


def generate_gradcam_results(num_images: int = 3) -> Path:
    """
    生成若干张肺炎样本的 Grad-CAM 可视化结果，并保存到 gradcam_results.png。

    - 每个样本显示两列：
      左：原始 X 光图像
      右：叠加 Grad-CAM 热力图后的可视化结果
    """
    device = get_device()
    print(f"使用设备: {device}")

    model = load_trained_model(device)

    # ResNet18 最后一个卷积层通常是 layer4 的最后一个 BasicBlock 的 conv2
    target_layer = model.layer4[-1].conv2

    image_paths, _, class_names = select_random_pneumonia_images(num_images=num_images)

    num_images = len(image_paths)
    fig, axes = plt.subplots(num_images, 2, figsize=(8, 4 * num_images))

    if num_images == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, image_path in enumerate(image_paths):
        # 原始图像（用于可视化）
        rgb_img = load_original_image(image_path)  # (H, W, 3), [0,1]

        # 预处理后张量（用于模型与 Grad-CAM）
        input_tensor = preprocess_for_model(image_path, device)

        # 以“PNEUMONIA”类别作为目标
        if "PNEUMONIA" in class_names:
            pneumonia_index = class_names.index("PNEUMONIA")
        else:
            pneumonia_index = 1 if len(class_names) > 1 else 0

        # 计算 Grad-CAM 热力图（H, W），范围约为 [0,1]
        heatmap = compute_gradcam(
            model=model,
            input_tensor=input_tensor,
            target_layer=target_layer,
            target_class=pneumonia_index,
        )

        # 将热力图叠加到原图上，得到伪彩色可视化结果
        cam_image = overlay_heatmap_on_image(rgb_img, heatmap, alpha=0.4)

        # 左图：原始 X 光片（灰度）
        ax_orig = axes[row_idx, 0]
        ax_orig.imshow(rgb_img[..., 0], cmap="gray")
        ax_orig.set_title(f"原始图像\n{image_path.name}", fontsize=10)
        ax_orig.axis("off")

        # 右图：叠加 Grad-CAM 热力图后的彩色图
        ax_cam = axes[row_idx, 1]
        ax_cam.imshow(cam_image)
        ax_cam.set_title("Grad-CAM 热力图叠加", fontsize=10)
        ax_cam.axis("off")

    plt.tight_layout()

    project_root = Path(__file__).resolve().parent
    output_path = project_root / "gradcam_results.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    print(f"Grad-CAM 可视化结果已保存到: {output_path}")
    return output_path


if __name__ == "__main__":
    generate_gradcam_results(num_images=3)


