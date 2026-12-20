"""Tests for categorical encoding modules."""

import pytest
import torch


class TestOneHotEncoder:
    def test_basic_encoding(self):
        from mvbo.encodings.one_hot import OneHotEncoder
        X = torch.tensor([[1.0, 0.0], [2.0, 2.0]], dtype=torch.float64)
        enc = OneHotEncoder()
        X_enc = enc.fit_transform(X, cat_dims=[1], cat_cardinalities=[3])
        # Col 0 (continuous) + 3 one-hot cols = 4 output cols
        assert X_enc.shape == (2, 4)
        # First row: cat=0 -> [1, 0, 0]
        assert torch.allclose(X_enc[0, 1:], torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))
        # Second row: cat=2 -> [0, 0, 1]
        assert torch.allclose(X_enc[1, 1:], torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64))

    def test_continuous_col_preserved(self):
        from mvbo.encodings.one_hot import OneHotEncoder
        X = torch.tensor([[3.14, 1.0]], dtype=torch.float64)
        enc = OneHotEncoder()
        X_enc = enc.fit_transform(X, cat_dims=[1], cat_cardinalities=[2])
        assert float(X_enc[0, 0]) == pytest.approx(3.14)

    def test_transform_before_fit_raises(self):
        from mvbo.encodings.one_hot import OneHotEncoder
        enc = OneHotEncoder()
        X = torch.rand(3, 2)
        with pytest.raises(RuntimeError):
            enc.transform(X)


class TestLabelEncoder:
    def test_passthrough(self):
        from mvbo.encodings.label import LabelEncoder
        X = torch.tensor([[1.5, 2.0, 0.0], [3.0, 1.0, 2.0]], dtype=torch.float64)
        enc = LabelEncoder()
        X_enc = enc.fit_transform(X, cat_dims=[2])
        assert X_enc.shape == X.shape
        # Categorical col should be rounded integers
        assert float(X_enc[0, 2]) == 0.0
        assert float(X_enc[1, 2]) == 2.0
        # Continuous cols unchanged
        assert float(X_enc[0, 0]) == pytest.approx(1.5)
