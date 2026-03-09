from __future__ import annotations

from pathlib import Path

import matplotlib

# 使用无界面后端，将图像保存为文件
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from data_loader import create_dataloaders  # noqa: E402
from model import build_model  # noqa: E402


def get_device() -> torch.device:
    """
    与训练脚本保持一致的设备选择策略：
    - 优先使用 CUDA
    - 其次尝试 MPS（Mac Apple 芯片）
    - 否则使用 CPU
    """
    if torch.cuda.is_available():
        return torch.device("cuda")

    mps_available = getattr(torch.backends, "mps", None)
    if mps_available is not None and torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def evaluate() -> None:
    """
    在测试集上对保存的最佳模型进行评估：
    - 加载 best_model.pth 权重
    - 遍历测试集，收集真实标签与预测结果 / 概率
    - 计算各类指标并打印
    - 绘制并保存混淆矩阵与 ROC 曲线
    """
    device = get_device()
    print(f"使用设备: {device}")

    project_root = Path(__file__).resolve().parent
    best_model_path = project_root / "best_model.pth"
    if not best_model_path.exists():
        raise FileNotFoundError(f"未找到最佳模型权重文件: {best_model_path}")

    # 只需要测试集 DataLoader
    _, _, test_loader, class_names = create_dataloaders(batch_size=32, num_workers=0)

    num_classes = len(class_names)
    print(f"类别: {class_names} (共 {num_classes} 类)")

    # 构建模型并加载权重
    model = build_model(num_classes=num_classes)
    state_dict = torch.load(best_model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    all_labels: list[int] = []
    all_preds: list[int] = []
    all_probs: list[float] = []  # 针对“阳性类”的预测概率，用于 ROC / AUC

    # 将“PNEUMONIA”作为阳性类（如果存在），否则默认取索引 1
    if "PNEUMONIA" in class_names:
        positive_index = class_names.index("PNEUMONIA")
    else:
        positive_index = 1 if num_classes > 1 else 0

    with torch.inference_mode():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)

            # 计算每个样本属于“阳性类”的概率（使用 softmax）
            probs = F.softmax(outputs, dim=1)
            pos_probs = probs[:, positive_index]

            _, preds = torch.max(outputs, dim=1)

            all_labels.extend(targets.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(pos_probs.cpu().tolist())

    # 转为张量或列表后使用 sklearn 计算指标
    y_true = torch.tensor(all_labels).numpy()
    y_pred = torch.tensor(all_preds).numpy()
    y_score = torch.tensor(all_probs).numpy()

    # 计算基本分类指标（以“阳性类”为正类）
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, pos_label=positive_index, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=positive_index, zero_division=0)  # 敏感度 / 召回率
    f1 = f1_score(y_true, y_pred, pos_label=positive_index, zero_division=0)

    # 混淆矩阵：用于计算特异度
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    # 对二分类问题，混淆矩阵形式通常为：
    # [[TN, FP],
    #  [FN, TP]]
    if num_classes == 2:
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    else:
        # 多分类情况下可以使用宏平均或微平均特异度，这里简单置为 NaN 或按需扩展
        specificity = float("nan")

    # ROC 曲线与 AUC
    fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=positive_index)
    auc_value = roc_auc_score(y_true, y_score)

    # 打印所有指标
    print("===== 测试集评估结果 =====")
    print(f"Accuracy (准确率):      {accuracy:.4f}")
    print(f"Precision (精确率):     {precision:.4f}")
    print(f"Recall/Sensitivity (召回率/敏感度): {recall:.4f}")
    print(f"Specificity (特异度):   {specificity:.4f}")
    print(f"F1-Score:               {f1:.4f}")
    print(f"AUC:                    {auc_value:.4f}")

    # ===== 绘制并保存混淆矩阵 =====
    fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax_cm,
    )
    ax_cm.set_xlabel("预测标签")
    ax_cm.set_ylabel("真实标签")
    ax_cm.set_title("Confusion Matrix")
    plt.tight_layout()

    cm_path = project_root / "confusion_matrix.png"
    fig_cm.savefig(cm_path, dpi=150)
    plt.close(fig_cm)
    print(f"混淆矩阵已保存到: {cm_path}")

    # ===== 绘制并保存 ROC 曲线 =====
    fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
    ax_roc.plot(fpr, tpr, label=f"ROC curve (AUC = {auc_value:.3f})", color="darkorange", linewidth=2)
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax_roc.set_xlim([0.0, 1.0])
    ax_roc.set_ylim([0.0, 1.05])
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)")
    ax_roc.set_title("ROC Curve")
    ax_roc.legend(loc="lower right")
    plt.tight_layout()

    roc_path = project_root / "roc_curve.png"
    fig_roc.savefig(roc_path, dpi=150)
    plt.close(fig_roc)
    print(f"ROC 曲线已保存到: {roc_path}")


if __name__ == "__main__":
    evaluate()

