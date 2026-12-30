"""Continuation probabilities and design-based estimation for fail-fast CI."""

import math

import numpy as np


def quota_parts(n, p):
    """Represent the expected audit count by its floor and rounding probability."""
    mean = n * p
    base = np.floor(mean).astype(int)
    return base, mean - base


def allocate(cost, probability, budget, floor=0.05):
    """Minimize predicted residual variance at an expected runner-time budget."""
    cost = np.asarray(cost, dtype=float)
    probability = np.asarray(probability, dtype=float)
    if (not 0 < floor <= budget <= 1 or probability.shape != cost.shape or np.any(cost <= 0)
            or np.any(~np.isfinite(cost)) or np.any(~np.isfinite(probability))
            or np.any((probability < 0) | (probability > 1))):
        raise ValueError("Invalid costs, probabilities, or budget")
    if not len(cost) or budget == floor or budget == 1:
        return np.full_like(cost, budget)
    variance = np.maximum(probability * (1 - probability), 1e-6)
    weights = np.sqrt(variance / cost)
    low, high = 0.0, 1.0 / weights.min()
    target = budget * cost.sum()
    for _ in range(34):
        scale = (low + high) / 2
        spent = np.dot(cost, np.clip(scale * weights, floor, 1))
        if spent <= target:
            low = scale
        else:
            high = scale
    return np.clip(low * weights, floor, 1)


def allocate_groups(cost, probability, budget, starts, floor=0.05):
    """Vectorized implementation for contiguous cohorts."""
    cost = np.asarray(cost, dtype=float)
    lengths = np.diff(np.append(starts, len(cost)))
    weights = np.sqrt(np.maximum(probability * (1 - probability), 1e-6) / cost)
    target = budget * np.add.reduceat(cost, starts)
    lo = np.zeros(len(starts))
    hi = 1.0 / np.minimum.reduceat(weights, starts)
    for _ in range(34):
        scales = (lo + hi) / 2
        pi = np.clip(np.repeat(scales, lengths) * weights, floor, 1)
        affordable = np.add.reduceat(pi * cost, starts) <= target
        lo = np.where(affordable, scales, lo)
        hi = np.where(affordable, hi, scales)
    return np.clip(np.repeat(lo, lengths) * weights, floor, 1)


def estimate(observed, selected, propensity, prediction):
    """Estimate the hidden failure total; unselected labels may be absent."""
    observed = np.asarray(observed, dtype=float)
    selected = np.asarray(selected, dtype=bool)
    propensity = np.asarray(propensity, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if not (observed.shape == selected.shape == propensity.shape == prediction.shape):
        raise ValueError("Audit inputs must have the same shape")
    if np.any((propensity <= 0) | (propensity > 1) | ~np.isfinite(propensity)):
        raise ValueError("Positive, finite inclusion probabilities are required")
    if np.any(~np.isin(observed[selected], [0, 1])) or np.any(~np.isfinite(prediction)):
        raise ValueError("Every selected job requires a binary result")
    return float(prediction.sum() + ((observed[selected] - prediction[selected]) / propensity[selected]).sum())


def exact_check():
    import itertools

    cases = 0
    for n in range(1, 7):
        prediction = np.linspace(0.12, 0.88, n)
        cost = np.linspace(1, 150, n)
        for budget in (0.1, 0.2, 0.5):
            propensity = allocate(cost, prediction, budget)
            assert abs(np.dot(cost, propensity) - budget * cost.sum()) < 2e-6
            assert np.allclose(propensity, allocate_groups(cost, prediction, budget, np.array([0])))
            for truth in itertools.product((0, 1), repeat=n):
                truth = np.asarray(truth)
                mean, second = 0.0, 0.0
                for selection in itertools.product((False, True), repeat=n):
                    selection = np.asarray(selection)
                    mass = np.where(selection, propensity, 1 - propensity).prod()
                    seen = np.where(selection, truth, np.nan)
                    value = estimate(seen, selection, propensity, prediction)
                    mean += mass * value
                    second += mass * (value - truth.sum())**2
                    cases += 1
                theoretical = (((1 - propensity) / propensity) * (truth - prediction)**2).sum()
                assert math.isclose(mean, truth.sum(), abs_tol=1e-10)
                assert math.isclose(second, theoretical, abs_tol=1e-9)
    return cases
