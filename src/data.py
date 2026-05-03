import torch
from torch.utils.data import DataLoader, TensorDataset, random_split


def make_classification_data(n_samples=512, noise=0.2, seed=42):
    """生成二维合成二分类数据。

    两类数据分别围绕 (-1, -1) 和 (1, 1) 分布，适合用一个小型 MLP 学习。
    """
    generator = torch.Generator().manual_seed(seed)
    class0_count = n_samples // 2
    class1_count = n_samples - class0_count

    # 第一类标签为 0，第二类标签为 1。
    x0 = torch.randn(class0_count, 2, generator=generator) * noise + torch.tensor([-1.0, -1.0])
    x1 = torch.randn(class1_count, 2, generator=generator) * noise + torch.tensor([1.0, 1.0])
    y0 = torch.zeros(class0_count, 1)
    y1 = torch.ones(class1_count, 1)

    features = torch.cat([x0, x1], dim=0).float()
    labels = torch.cat([y0, y1], dim=0).float()

    # 打乱样本顺序，避免训练时先看到全部 0 类再看到全部 1 类。
    indices = torch.randperm(n_samples, generator=generator)
    return features[indices], labels[indices]


def create_dataloaders(n_samples=512, batch_size=32, train_ratio=0.8, seed=42):
    """创建训练集和验证集 DataLoader。"""
    features, labels = make_classification_data(n_samples=n_samples, seed=seed)
    dataset = TensorDataset(features, labels)

    train_size = int(n_samples * train_ratio)
    val_size = n_samples - train_size
    split_generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=split_generator)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader
