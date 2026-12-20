"""Thompson Sampling acquisition from bar distribution or GP posterior."""

from __future__ import annotations

import torch

from mvbo.surrogates.base import BaseSurrogate


def thompson_sample_bar(dist: object) -> torch.Tensor:
    """Draw a Thompson sample from a TabPFN bar distribution.

    For each test point, samples one bin from the discrete distribution and
    returns the bin centre as the sample. This is exact Thompson Sampling
    without Gaussian approximation.

    Args:
        dist: TabPFN bar distribution with .logits (m, n_bins) and
              .criterion.borders (n_bins+1,) attributes.

    Returns:
        (m,) sampled values (one per test point).
    """
    # dist is a FullOutputDict (plain dict) with keys "criterion" and "logits".
    try:
        borders = dist["criterion"].borders
        bin_centres = (borders[:-1] + borders[1:]) / 2.0
        logits = dist["logits"]  # (m, n_bins)
    except (KeyError, TypeError) as e:
        raise AttributeError(
            f"Unexpected bar distribution format. "
            f"Expected a dict with 'criterion' and 'logits' keys. Error: {e}"
        ) from e

    bin_centres = torch.as_tensor(bin_centres, dtype=torch.float64)  # (n_bins,)
    probs = torch.softmax(logits, dim=-1)  # (m, n_bins)
    sampled_bins = torch.multinomial(probs.float(), num_samples=1).squeeze(-1)  # (m,)
    return bin_centres[sampled_bins]  # (m,)


class ThompsonSampling:
    """Thompson Sampling acquisition.

    Samples a function from the surrogate posterior and picks the minimiser.
    With a bar distribution, this is exact; with a GP, draws from the
    multivariate Gaussian posterior.
    """

    def __call__(self, X: torch.Tensor, surrogate: BaseSurrogate) -> torch.Tensor:
        """Draw Thompson samples at candidate points.

        Args:
            X: (m, d) candidate points.
            surrogate: Fitted surrogate model.

        Returns:
            (m,) NEGATED sampled objective values (higher = better candidate),
            matching the UCB convention so AcquisitionOptimizer's argmax selects
            the candidate with the LOWEST sampled objective. Samples are drawn
            independently per candidate (marginal TS = sampling from p_best of
            the product joint); there is no cross-candidate coupling.
        """
        dist = surrogate.predict_distribution(X)
        if dist is not None:
            return -thompson_sample_bar(dist)

        # GP fallback: sample independently from the marginal N(mean, var)
        mean, variance = surrogate.predict(X)
        sigma = variance.clamp(min=0.0).sqrt()
        noise = torch.randn_like(mean)
        return -(mean + sigma * noise)
