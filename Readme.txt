EE6483 Project 2 - 项目框架设计                                                                                                                                              │
│                                                                                                                                                                              │
│ Context                                                                                                                                                                      │
│                                                                                                                                                                              │
│ 为 EE6483 课程 Mini Project (Option 2) 设计完整的代码框架，实现：                                                                                                            │
│ 1. Dogs vs. Cats 二分类（主任务）                                                                                                                                            │
│ 2. CIFAR-10 多分类扩展（扩展任务）                                                                                                                                           │
│                                                                                                                                                                              │
│ 数据集现状：                                                                                                                                                                 │
│ - datasets/train/dog/: 已有数据 ✅                                                                                                                                           │
│ - datasets/train/cat/: 已补充数据 ✅                                                                                                                                         │
│ - datasets/val/dog/: 2,500 张                                                                                                                                                │
│ - datasets/val/cat/: 2,500 张                                                                                                                                                │
│ - datasets/test/: 500 张（待预测）                                                                                                                                           │
│                                                                                                                                                                              │
│ ---                                                                                                                                                                          │
│ 目标目录结构                                                                                                                                                                 │
│                                                                                                                                                                              │
│ Simple_project/                                                                                                                                                              │
│ ├── datasets/               # 已存在，不修改原始文件                                                                                                                         │
│ ├── src/                                                                                                                                                                     │
│ │   ├── dataset.py          # Dataset 类 + DataLoader 工厂函数                                                                                                               │
│ │   ├── models.py           # 模型定义（CustomCNN + ResNet迁移）                                                                                                             │
│ │   ├── train.py            # 训练 + 验证循环                                                                                                                                │
│ │   ├── predict.py          # 生成 submission.csv                                                                                                                            │
│ │   └── utils.py            # 可视化、指标计算                                                                                                                               │
│ ├── notebooks/                                                                                                                                                               │
│ │   ├── 01_EDA.ipynb               # 数据探索                                                                                                                                │
│ │   ├── 02_Dogs_vs_Cats.ipynb      # 主任务训练实验                                                                                                                          │
│ │   └── 03_CIFAR10.ipynb           # CIFAR-10 扩展                                                                                                                           │
│ ├── checkpoints/            # 模型权重保存                                                                                                                                   │
│ ├── results/                                                                                                                                                                 │
│ │   └── submission.csv      # 最终预测结果                                                                                                                                   │
│ ├── requirements.txt                                                                                                                                                         │
│ └── README.md                                                                                                                                                                │
│                                                                                                                                                                              │
│ ---                                                                                                                                                                          │
│ 各文件实现计划                                                                                                                                                               │
│                                                                                                                                                                              │
│ src/dataset.py                                                                                                                                                               │
│                                                                                                                                                                              │
│ - DogCatDataset(Dataset)：支持 train/val/test 模式                                                                                                                           │
│ - get_transforms(mode)：                                                                                                                                                     │
│   - train: RandomHorizontalFlip + RandomRotation(15) + ColorJitter + Normalize                                                                                               │
│   - val/test: Resize(224) + CenterCrop + Normalize                                                                                                                           │
│ - build_dataloaders(train_dir, val_dir, test_dir, batch_size)                                                                                                                │
│ - 处理 train/cat 为空的问题：在 build_dataloaders 中自动从 val 集划分                                                                                                        │
│                                                                                                                                                                              │
│ src/models.py                                                                                                                                                                │
│                                                                                                                                                                              │
│ - CustomCNN：4层卷积块（Conv+BN+ReLU+MaxPool）+ 全连接                                                                                                                       │
│ - ResNetClassifier(backbone='resnet18')：torchvision 预训练，替换最后 FC 层                                                                                                  │
│ - get_model(name, pretrained=True) 工厂函数                                                                                                                                  │
│                                                                                                                                                                              │
│ src/train.py                                                                                                                                                                 │
│                                                                                                                                                                              │
│ - Trainer 类：                                                                                                                                                               │
│   - train_epoch() / val_epoch()                                                                                                                                              │
│   - 保存最优 checkpoint（checkpoints/best_model.pth）                                                                                                                        │
│   - 支持早停（patience=5）                                                                                                                                                   │
│   - 固定随机种子（seed=42）                                                                                                                                                  │
│ - 超参数：lr=1e-4, batch_size=32, epochs=20, optimizer=AdamW, scheduler=CosineAnnealingLR                                                                                    │
│                                                                                                                                                                              │
│ src/predict.py                                                                                                                                                               │
│                                                                                                                                                                              │
│ - 加载 checkpoint，对 test/ 中 500 张图推理                                                                                                                                  │
│ - 输出 results/submission.csv（列：id, label，1=dog，0=cat）                                                                                                                 │
│                                                                                                                                                                              │
│ src/utils.py                                                                                                                                                                 │
│                                                                                                                                                                              │
│ - plot_training_curves()：loss/accuracy 曲线                                                                                                                                 │
│ - show_predictions()：可视化预测结果（含误分类）                                                                                                                             │
│ - compute_metrics()：accuracy, confusion matrix                                                                                                                              │
│                                                                                                                                                                              │
│ notebooks/02_Dogs_vs_Cats.ipynb                                                                                                                                              │
│                                                                                                                                                                              │
│ 完整实验流程：                                                                                                                                                               │
│ 1. 数据加载与可视化                                                                                                                                                          │
│ 2. CustomCNN 训练（baseline）                                                                                                                                                │
│ 3. ResNet-18 迁移学习训练                                                                                                                                                    │
│ 4. 对比两模型 val accuracy                                                                                                                                                   │
│ 5. 误差分析（错误样本可视化）                                                                                                                                                │
│ 6. 生成 submission.csv                                                                                                                                                       │
│                                                                                                                                                                              │
│ notebooks/03_CIFAR10.ipynb                                                                                                                                                   │
│                                                                                                                                                                              │
│ 1. 加载 torchvision CIFAR-10                                                                                                                                                 │
│ 2. 复用 ResNetClassifier（修改 num_classes=10）                                                                                                                              │
│ 3. 模拟类别不平衡（将部分类采样减少 80%）                                                                                                                                    │
│ 4. 方法1：WeightedRandomSampler                                                                                                                                              │
│ 5. 方法2：类别权重损失（weight 参数传入 CrossEntropyLoss）                                                                                                                   │
│                                                                                                                                                                              │
│ ---                                                                                                                                                                          │
│ 技术选型                                                                                                                                                                     │
│                                                                                                                                                                              │
│ - 框架: PyTorch + torchvision                                                                                                                                                │
│ - 主模型: ResNet-18（迁移学习，ImageNet预训练）                                                                                                                              │
│ - 对比模型: 自定义 4 层 CNN                                                                                                                                                  │
│ - 损失函数: BCEWithLogitsLoss（二分类）/ CrossEntropyLoss（CIFAR-10）                                                                                                        │
│ - 优化器: AdamW（lr=1e-4, weight_decay=1e-4）                                                                                                                                │
│ - 学习率调度: CosineAnnealingLR                                                                                                                                              │
│                                                                                                                                                                              │
│ ---                                                                                                                                                                          │
│ 验证方式                                                                                                                                                                     │
│                                                                                                                                                                              │
│ 1. 运行 python src/train.py 完成训练，查看 val accuracy（目标 >90%）                                                                                                         │
│ 2. 运行 python src/predict.py 生成 results/submission.csv                                                                                                                    │
│ 3. 检查 submission.csv 格式：500行，两列（id, label）                                                                                                                        │
│ 4. 在 notebook 中运行误差分析 cell，查看误分类样本图像                