from torch import nn


class SimpleMLP(nn.Module):
    """用于二维二分类的小型多层感知机。"""

    def __init__(self, input_dim=2, hidden_dim=16, output_dim=1):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        # 返回未经过 sigmoid 的 logits，训练时配合 BCEWithLogitsLoss 使用。
        return self.network(x)
