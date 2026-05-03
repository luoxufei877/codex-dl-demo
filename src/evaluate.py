import torch


def accuracy(logits, targets):
    """根据模型 logits 和真实标签计算二分类准确率。"""
    with torch.no_grad():
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities >= 0.5).float()
        return (predictions == targets).float().mean().item()
