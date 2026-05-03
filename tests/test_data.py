from src.data import make_classification_data


def test_make_classification_data_shapes():
    features, labels = make_classification_data(n_samples=100, seed=123)

    assert features.shape == (100, 2)
    assert labels.shape == (100, 1)
