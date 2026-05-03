import torch

from src.model import SimpleMLP


def test_simple_mlp_output_shape():
    model = SimpleMLP(hidden_dim=16)
    inputs = torch.randn(8, 2)

    outputs = model(inputs)

    assert outputs.shape == (8, 1)
