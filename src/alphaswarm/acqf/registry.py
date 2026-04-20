"""Acquisition function registry and helpers."""

import inspect
from collections.abc import Callable

from alphaswarm.acqf.batch_acquisition import qei, qpi, qucb
from alphaswarm.acqf.policies import (
    alpha_pso,
    canonical_pso,
    exploitative_BO,
    qNEHVI,
    sobol,
)


def acqf_manager(func: Callable, **kwargs):
    """Decorator to manage the acquisition functions."""
    valid_kwargs = inspect.signature(func).parameters

    filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_kwargs}

    return func(**filtered_kwargs)


algos_mapping = {
    "canonical-pso": canonical_pso,
    "alpha-pso": alpha_pso,
    "qnehvi": qNEHVI,
    "sobol": sobol,
    "exploitative-bo": exploitative_BO,
    "qpi": qpi,
    "qei": qei,
    "qucb": qucb,
}


__all__ = [
    "acqf_manager",
    "algos_mapping",
    "alpha_pso",
    "canonical_pso",
    "exploitative_BO",
    "qNEHVI",
    "sobol",
    "qpi",
    "qei",
    "qucb",
]
