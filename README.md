## 项目简介

本项目实现了一个 **基于深度学习的胸部 X 光肺炎智能筛查系统**，使用 Kaggle 上的 `Chest X-Ray Images (Pneumonia)` 数据集，对 **正常（NORMAL）** 与 **肺炎（PNEUMONIA）** 两类胸片进行自动分类与可视化解释。

系统采用 **ResNet18 预训练模型 + 迁移学习** 作为核心分类器，配合针对胸部 X 光的专用数据增强策略，并通过严谨的 **临床评估指标（准确率、敏感度、特异度、ROC-AUC 等）和 Grad-CAM 可解释性分析**，为临床医生提供参考级别的辅助诊断信息。

---

## 环境依赖与安装

### 运行环境

- **Python**: 建议 ≥ 3.10  
- **操作系统**: macOS / Linux / Windows（已在 Apple Silicon 上验证）

### 主要依赖库

- **深度学习与图像处理**
  - `torch`
  - `torchvision`
  - `Pillow`
  - `scikit-image`
- **数据集下载**
  - `kagglehub`（内部依赖 `kagglesdk`）
- **可视化与评估**
  - `matplotlib`
  - `seaborn`
  - `scikit-learn`
  - `pandas`
  - `numpy`

### 安装步骤（示例）

在项目根目录下，建议创建并激活虚拟环境后安装依赖：

```bash
# 可选：创建虚拟环境
python -m venv .venv
source .venv/bin/activate   # Windows 使用 .venv\Scripts\activate

# 安装核心依赖
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu  # 或根据本机 GPU 选择合适源

python -m pip install \
    kagglehub matplotlib seaborn scikit-learn scikit-image \
    pillow pandas numpy
```

> 如需使用 Kaggle 账号访问私有资源，请参考 `kagglehub` 官方文档配置认证信息。本项目所用数据集为公开数据集。

---

## 数据集与数据流设计

### 数据来源

- 数据集：**Chest X-Ray Images (Pneumonia)**  
  - Kaggle 地址：`paultimothymooney/chest-xray-pneumonia`
  - 数据结构（下载解压后示意）：
    - `train/`：训练集（NORMAL / PNEUMONIA）
    - `val/`：验证集
    - `test/`：测试集

### 数据下载与组织

- **`download_data.py`**
  - 使用 `kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")` 自动下载数据。
  - 将下载完成的数据移动至项目根目录下的 `data/` 文件夹中。
  - 对数据路径进行基本完整性校验。

数据下载完成后，目录大致为：

```text
data/
  <kaggle-version>/
    chest_xray/
      chest_xray/
        train/
        val/
        test/
```

### 数据加载与预处理

- **`data_loader.py`**
  - **自动寻址**：在 `data/` 下递归搜索，自动找到同时包含 `train/val/test` 子目录的数据根路径（无需手动写死版本号）。
  - **图像预处理（transforms）**：
    - **统一尺寸**：`Resize(224×224)`
    - **张量化**：`ToTensor()`
    - **归一化**：使用 **ImageNet 标准均值 / 方差**  
      - `mean = [0.485, 0.456, 0.406]`  
      - `std  = [0.229, 0.224, 0.225]`
  - **训练集增强（Data Augmentation）**（针对胸片特点设计）：
    - 小角度随机旋转（±10°）
    - 轻微仿射变换（2% 内平移，5% 内缩放）
    - **显式禁用水平翻转**（避免左右结构被颠倒，保持心脏位置的临床语义）
  - **数据装载接口**：
    - `create_dataloaders(batch_size=32, num_workers=0)`  
      返回 `(train_loader, val_loader, test_loader, class_names)`，并封装为 `torch.utils.data.DataLoader`。

---

## 模型架构与训练流程

### 模型架构：ResNet18 迁移学习

- **`model.py`**
  - 使用 `torchvision.models.resnet18(weights=ResNet18_Weights.DEFAULT)` 加载 **ImageNet 预训练权重**。
  - 冻结方式可根据需求进一步扩展（当前版本为端到端可训练）。
  - 替换最后一层全连接层：
    - 原始：`fc: Linear(in_features, 1000)`
    - 当前：`fc: Linear(in_features, 2)`，对应 `["NORMAL", "PNEUMONIA"]` 二分类任务。
  - 提供统一构建接口：
    - `build_model(num_classes: int = 2) -> nn.Module`

### 训练脚本与策略

- **`train.py`**
  - **设备选择策略**：
    - 优先使用 `CUDA`（NVIDIA GPU）
    - 否则在 macOS 上尝试 `MPS`（Apple Silicon）
    - 若均不可用则回退到 `CPU`
  - **损失函数**：
    - `nn.CrossEntropyLoss`
  - **优化器**：
    - `torch.optim.Adam(model.parameters(), lr=1e-4)`
  - **训练循环**：
    - 默认 `num_epochs = 8`（可配置为 5–10 轮）
    - 每个 Epoch 执行：
      - **训练阶段**：计算 `Train Loss` 与 `Train Acc`
      - **验证阶段**：计算 `Val Loss` 与 `Val Acc`
      - 控制台打印：  
        `Epoch [e/E] Train Loss, Train Acc, Val Loss, Val Acc, Time`
  - **最佳模型保存机制**：
    - 跟踪验证集准确率 `Val Acc` 的历史最优值 `best_val_acc`
    - 若当前 Epoch 的 `Val Acc` 超过历史最优，则保存权重至：
      - `best_model.pth`

---

## 临床评估结果（测试集）

评估脚本 **`evaluate.py`** 会：

- 加载 `best_model.pth`，在测试集上前向推理。
- 以 `PNEUMONIA` 为阳性类，计算并打印以下指标：

- **Accuracy（准确率）**: **0.9183**
- **Precision（精确率）**: **0.8951**
- **Recall / Sensitivity（召回率 / 敏感度）**: **0.9846**
- **Specificity（特异度）**: **0.8077**
- **F1-Score**: **0.9377**
- **AUC（ROC 曲线下面积）**: **0.9804**

> 从结果可以看出，本模型在肺炎识别任务上具有 **极高的敏感度和 AUC**，对肺炎病例的检出能力较强，同时保持了较高的整体准确率与 F1-Score。特异度略低，提示在部分正常样本上存在一定比例的“过度提示”，这一点在实际部署时可根据临床场景进行阈值或策略调整。

### 混淆矩阵（Confusion Matrix）

由 `evaluate.py` 自动生成并保存在项目根目录：

```markdown
![Confusion Matrix](confusion_matrix.png)
```

### ROC 曲线与 AUC

同样由 `evaluate.py` 自动生成：

```markdown
![ROC Curve](roc_curve.png)
```

---

## 模型可解释性：Grad-CAM 可视化

为提升临床可解释性，本项目实现了 **Grad-CAM（Gradient-weighted Class Activation Mapping）**，用于定位模型在进行“肺炎”判断时，网络重点关注的胸片区域。

- **`explain.py`**
  - 由于第三方 `pytorch-grad-cam` 在当前环境中不可用，本项目 **手工实现了 Grad-CAM**：
    - 在 ResNet18 的最后一个卷积层 `layer4[-1].conv2` 上注册前向与反向钩子：
      - 前向钩子：缓存激活特征图 \(A \in \mathbb{R}^{C \times H \times W}\)
      - 反向钩子：缓存梯度 \(\frac{\partial y^c}{\partial A}\)
    - 对每个通道做全局平均池化得到权重 \(\alpha_k\)，并构建：
      \[
      \text{CAM}^c = \mathrm{ReLU}\left(\sum_k \alpha_k A^k\right)
      \]
    - 归一化后双线性插值至原图大小，使用 `jet` 伪彩色热力图叠加到灰度胸片上。
  - 默认从 **测试集中的 `PNEUMONIA` 子目录随机抽取 3 张肺炎样本**，生成原图 + Grad-CAM 叠加对比图。
  - 输出保存为：
    - `gradcam_results.png`

在 README 中预留展示位置：

```markdown
![Grad-CAM Explanations](gradcam_results.png)
```

> 从 Grad-CAM 可视化中，可以直观地观察到模型在肺部区域的聚焦情况，有助于发现模型是否过度依赖非病灶区域（如下缘文字、水印或边缘伪影），为后续数据清洗与模型迭代提供依据。

---

## 使用流程总结

- **1. 下载数据**
  - 确保已正确配置 Kaggle 访问环境（如有需要），然后在项目根目录执行：
    ```bash
    python download_data.py
    ```

- **2. 构建数据加载器与模型**
  - 训练脚本会自动调用 `create_dataloaders` 和 `build_model`，无需手动干预。

- **3. 训练模型**
  ```bash
  TORCH_HOME=. MPLCONFIGDIR=. python train.py
  ```
  - 训练完成后会在根目录生成：
    - `best_model.pth`

- **4. 测试集评估**
  ```bash
  TORCH_HOME=. MPLCONFIGDIR=. python evaluate.py
  ```
  - 控制台输出各项指标，并生成：
    - `confusion_matrix.png`
    - `roc_curve.png`

- **5. Grad-CAM 可解释性分析**
  ```bash
  TORCH_HOME=. MPLCONFIGDIR=. python explain.py
  ```
  - 生成：
    - `gradcam_results.png`

---

## 致谢与参考

- Kaggle 数据集作者：**Paul Timothy Mooney** — *Chest X-Ray Images (Pneumonia)*。
- PyTorch 与 torchvision 社区提供的 ResNet18 预训练模型。
- Grad-CAM 原始论文：  
  - **Selvaraju et al.**, *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017.

本项目面向科研与教学使用，所有模型输出仅作为 **辅助决策参考**，**不能直接替代临床医生的专业判断**。在真实医疗场景中使用前，需结合更大规模、多中心、多设备的数据进行严格验证与监管审批。  

