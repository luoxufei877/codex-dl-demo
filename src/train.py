import argparse

import torch
from torch import nn

from src.data import create_dataloaders
from src.evaluate import accuracy
from src.model import SimpleMLP


def train_one_epoch(model, dataloader, loss_fn, optimizer, device):
    """训练一个 epoch，并返回平均 loss。"""
    model.train()
    total_loss = 0.0

    for features, labels in dataloader:
        features = features.to(device)
        labels = labels.to(device)

        logits = model(features)
        loss = loss_fn(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * features.size(0)

    return total_loss / len(dataloader.dataset)


def evaluate_model(model, dataloader, loss_fn, device):
    """在验证集上计算平均 loss 和 accuracy。"""
    model.eval()
    total_loss = 0.0
    total_correct = 0.0
    total_samples = 0

    with torch.no_grad():
        for features, labels in dataloader:
            features = features.to(device)
            labels = labels.to(device)

            logits = model(features)
            loss = loss_fn(logits, labels)
            batch_accuracy = accuracy(logits, labels)

            total_loss += loss.item() * features.size(0)
            total_correct += batch_accuracy * features.size(0)
            total_samples += features.size(0)

    return total_loss / total_samples, total_correct / total_samples


def main():
    parser = argparse.ArgumentParser(description="训练一个简单的 PyTorch 二分类 MLP。")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    # 自动选择 CUDA 或 CPU。
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader = create_dataloaders(batch_size=args.batch_size)
    model = SimpleMLP(hidden_dim=16).to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_accuracy = evaluate_model(model, val_loader, loss_fn, device)
        print(
            f"Epoch {epoch:02d}/{args.epochs} "
            f"- loss: {train_loss:.4f} "
            f"- val_loss: {val_loss:.4f} "
            f"- accuracy: {val_accuracy:.4f}"
        )


if __name__ == "__main__":
    main()
