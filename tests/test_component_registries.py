"""Component registries — transform-side coverage for the factorable framework.

The first slice of the "factorable framework" plumbing (see
``docs/migration_method_registry.md``): the x-side and y-side transform
pipelines are now picked by name from
``mvbo.transforms.{input,output}_transforms`` registries, so a BO method's
transform choice is config-driven and adding a framework's contribution
(HEBO's Kumaraswamy input warp / Yeo-Johnson output transform, …) is a
one-class-plus-one-registry-line change. This test pins the registry shape
and round-trips every registered transform; behavioural parity of the
``bo_loop`` path is covered by ``tests/test_method_registry.py`` (the
``BoLoopMethod`` parity pin still holds → going through the registry
produces identical results to the old inline ``_make_*`` helpers).
"""

from __future__ import annotations

import torch

from mvbo.transforms import (
    INPUT_TRANSFORM_REGISTRY,
    OUTPUT_TRANSFORM_REGISTRY,
    get_input_transform,
    get_output_transform,
)


def test_input_transform_registry_shape() -> None:
    assert set(INPUT_TRANSFORM_REGISTRY) >= {"normalize", "none"}


def test_output_transform_registry_shape() -> None:
    assert set(OUTPUT_TRANSFORM_REGISTRY) >= {"standardize", "rank", "log", "none"}


def test_get_input_transform_instantiates_every_entry() -> None:
    for name in INPUT_TRANSFORM_REGISTRY:
        t = get_input_transform(name)
        # round-trip on a tiny mixed design tensor: 1 continuous + 1 categorical dim
        X = torch.tensor([[0.3, 1.0], [0.7, 0.0], [0.5, 1.0]], dtype=torch.float64)
        t.fit(X, cat_dims=[1], cont_dims=[0])
        Xt = t.transform(X)
        assert torch.allclose(t.untransform(Xt), X, atol=1e-6), f"{name}: round-trip failed"


def test_get_output_transform_instantiates_every_entry() -> None:
    y = torch.tensor([1.0, 5.0, 2.0, 8.0, 3.0], dtype=torch.float64)
    for name in OUTPUT_TRANSFORM_REGISTRY:
        t = get_output_transform(name)
        t.fit(y)
        yt = t.transform(y)
        # `rank` is not exactly invertible at the original points (empirical
        # quantile interpolation), so only require finiteness there.
        back = t.untransform(yt)
        assert torch.isfinite(back).all(), f"{name}: untransform produced non-finite values"
        if name in {"standardize", "log", "none"}:
            assert torch.allclose(back, y, atol=1e-5), f"{name}: round-trip failed"


def test_get_output_transform_forwards_kwargs() -> None:
    t = get_output_transform("log", epsilon=1e-5)
    assert t.epsilon == 1e-5


def test_unknown_transform_name_raises() -> None:
    import pytest

    with pytest.raises(ValueError, match="Unknown input transform"):
        get_input_transform("kumaraswamy_warp")  # not registered yet
    with pytest.raises(ValueError, match="Unknown output transform"):
        get_output_transform("yeo_johnson")  # not registered yet
