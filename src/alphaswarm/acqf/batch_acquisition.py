"""Batch Bayesian acquisition policies for the swarm formalism.

This module implements three classic Monte Carlo acquisition policies that operate on
top of the existing swarm abstraction:

    * `qPI`  - batch Probability of Improvement
    * `qEI`  - batch Expected Improvement
    * `qUCB` - batch Monte Carlo Upper Confidence Bound

Each policy moves the swarm to the next batch of promising candidates sampled from the
discrete design space defined by `swarm.X_norm`.

All three policies support multi-objective optimization via scalarization. By default,
they use equal weights (simple sum) across objectives, but custom weights can be
provided via the `weights` parameter to match the scalarization defined in
`objective_functions.py`.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.acquisition.monte_carlo import (
    qExpectedImprovement,
    qProbabilityOfImprovement,
    qUpperConfidenceBound,
)
from botorch.acquisition.objective import LinearMCObjective
from botorch.models.model_list_gp_regression import ModelListGP
from botorch.optim import optimize_acqf_discrete
from botorch.sampling import SobolQMCNormalSampler
from botorch.utils.transforms import standardize

from alphaswarm.acqf.acqfunc import get_index_from_lookup
from alphaswarm.acqf.policies import tkwargs, update_particle_position
from alphaswarm.swarms import Swarm
from alphaswarm.utils.tensor_types import Float, Int, typecheck
from alphaswarm.utils.utils import get_unique_indices


def _get_scalarization_weights(
    num_objectives: int, weights: list[float] | None = None
) -> torch.Tensor:
    """Get scalarization weights, defaulting to equal weights (sum) if not provided."""
    if weights is None:
        # Default to equal weights (simple sum)
        return torch.ones(num_objectives, **tkwargs)
    if len(weights) != num_objectives:
        raise ValueError(
            f"Number of weights ({len(weights)}) must match number of "
            f"objectives ({num_objectives})"
        )
    return torch.tensor(weights, **tkwargs)


def _compute_scalarized_best_f(
    y_train: Float["n #obj"],
    weights: torch.Tensor,
    best_f: float | None = None,
) -> float:
    """Compute the best scalarized value from training data.

    Args:
        y_train: Training outputs (must be standardized to match GP training).
        weights: Scalarization weights.
        best_f: Optional best value. If provided, must be in standardized space.
    """
    if best_f is not None:
        # User-provided best_f is assumed to be in standardized space
        return float(best_f)
    # Compute scalarized scores: weighted sum across objectives
    scalarized_scores = (y_train * weights).sum(dim=-1)
    return float(scalarized_scores.max().item())


def _build_sampler(num_mc_samples: int, seed: int) -> SobolQMCNormalSampler:
    """Create a Sobol sampler configured for double precision and the right device."""
    sample_shape = torch.Size([num_mc_samples])
    return SobolQMCNormalSampler(sample_shape=sample_shape, seed=seed)


@typecheck
def _prepare_search_space(
    swarm: Swarm, known_indices: set[int]
) -> tuple[Float["c m"], Int["c"]]:
    """Return the candidate matrix and mapping to the original design indices."""
    evaluation_matrix = swarm.X_norm
    indices = torch.arange(evaluation_matrix.size(0), device=evaluation_matrix.device)

    if known_indices:
        mask = torch.ones_like(indices, dtype=torch.bool)
        mask[list(known_indices)] = False
        # Ensure we still have candidates left; otherwise consider the full grid.
        if mask.sum() >= len(swarm):
            evaluation_matrix = evaluation_matrix[mask]
            indices = indices[mask]

    return evaluation_matrix, indices


def _sequential_greedy_opt(
    build_acq: Callable[[Float["b m"] | None], AcquisitionFunction],
    evaluation_matrix: Float["c m"],
    max_batch_eval: int,
    batch_size: int,
) -> Float["b m"]:
    """Greedy sequential selection for discrete q-batch acquisition functions."""
    candidates = torch.empty((0, evaluation_matrix.size(1)), **tkwargs)
    remaining = evaluation_matrix.clone()

    for _ in range(batch_size):
        X_pending = candidates if candidates.numel() else None
        acq_func = build_acq(X_pending)
        if remaining.numel() == 0:
            break
        candidate, _ = optimize_acqf_discrete(
            acq_function=acq_func,
            choices=remaining,
            max_batch_size=min(max_batch_eval, remaining.size(0)),
            q=1,
        )
        candidates = torch.cat([candidates, candidate], dim=0)
        best_idx = get_index_from_lookup(candidate, remaining)[0]
        remaining = torch.cat([remaining[:best_idx], remaining[best_idx + 1 :]], dim=0)

    return candidates


def _apply_candidates_to_swarm(
    swarm: Swarm,
    candidates: Float["b m"],
    known_indices: set[int],
) -> None:
    """Clamp the selected candidates to the grid and zero particle velocities."""
    for i, particle in enumerate(swarm.particles):
        candidate = candidates[i]
        update_particle_position(particle, candidate, known_indices, swarm.X_norm)
        particle.velocity = torch.zeros(swarm.dim).to(**tkwargs)


@typecheck
def qpi(
    swarm: Swarm,
    gps: ModelListGP,
    X_train: Float["n m"],  # noqa: ARG001 - kept for signature parity
    y_train: Float["n #obj"],
    seed: int,
    best_f: float | None = None,
    num_mc_samples: int = 256,
    max_batch_eval: int = 256,
    weights: list[float] | None = None,
) -> Swarm:
    """Move the swarm according to the batch Probability of Improvement policy.

    This function uses scalarized multi-objective optimization.

    Args:
        swarm: The particle swarm to update.
        gps: ModelListGP containing GP models for each objective.
        X_train: Training inputs (kept for signature parity).
        y_train: Training outputs for all objectives (non-standardized).
        seed: Random seed for the sampler.
        best_f: Optional best scalarized value
        num_mc_samples: Number of MC samples for the acquisition function.
        max_batch_eval: Maximum batch size for discrete optimization.
        weights: Scalarization weights for objectives. If None, uses equal weights.

    Returns:
        Updated swarm with new particle positions.
    """
    # Get scalarization weights and create objective
    num_objectives = y_train.shape[-1]
    scalarization_weights = _get_scalarization_weights(num_objectives, weights)
    objective = LinearMCObjective(weights=scalarization_weights)

    # Standardize y_train to match GP training (models are trained on standardized data)
    y_train_std = standardize(y_train)

    # Compute best scalarized value from standardized training data
    incumbent = _compute_scalarized_best_f(y_train_std, scalarization_weights, best_f)

    sampler = _build_sampler(num_mc_samples, seed)
    known_indices = get_unique_indices(swarm.idx_explored)
    evaluation_matrix, _ = _prepare_search_space(swarm, known_indices)

    @typecheck
    def build_acq(X_pending: Float["b m"] | None) -> AcquisitionFunction:
        return qProbabilityOfImprovement(
            model=gps,
            best_f=incumbent,
            sampler=sampler,
            objective=objective,
            X_pending=X_pending
            if X_pending is not None and X_pending.numel()
            else None,
        )

    candidates = _sequential_greedy_opt(
        build_acq=build_acq,
        evaluation_matrix=evaluation_matrix,
        max_batch_eval=max_batch_eval,
        batch_size=len(swarm),
    )
    if candidates.size(0) < len(swarm):
        candidates = torch.cat(
            [candidates, evaluation_matrix[: len(swarm) - candidates.size(0)]], dim=0
        )

    _apply_candidates_to_swarm(swarm, candidates, known_indices)
    return swarm


@typecheck
def qei(
    swarm: Swarm,
    gps: ModelListGP,
    X_train: Float["n m"],  # noqa: ARG001 - kept for signature parity
    y_train: Float["n #obj"],
    seed: int,
    best_f: float | None = None,
    num_mc_samples: int = 256,
    max_batch_eval: int = 256,
    weights: list[float] | None = None,
) -> Swarm:
    """Move the swarm according to the batch Expected Improvement policy.

    This function uses scalarized multi-objective optimization.

    Args:
        swarm: The particle swarm to update.
        gps: ModelListGP containing GP models for each objective.
        X_train: Training inputs (kept for signature parity).
        y_train: Training outputs for all objectives (non-standardized).
        seed: Random seed for the sampler.
        best_f: Optional best scalarized value.
        num_mc_samples: Number of MC samples for the acquisition function.
        max_batch_eval: Maximum batch size for discrete optimization.
        weights: Scalarization weights for objectives. If None, uses equal weights.

    Returns:
        Updated swarm with new particle positions.
    """
    # Get scalarization weights and create objective
    num_objectives = y_train.shape[-1]
    scalarization_weights = _get_scalarization_weights(num_objectives, weights)
    objective = LinearMCObjective(weights=scalarization_weights)

    # Standardize y_train to match GP training (models are trained on standardized data)
    y_train_std = standardize(y_train)

    # Compute best scalarized value from standardized training data
    incumbent = _compute_scalarized_best_f(y_train_std, scalarization_weights, best_f)

    sampler = _build_sampler(num_mc_samples, seed)
    known_indices = get_unique_indices(swarm.idx_explored)
    evaluation_matrix, _ = _prepare_search_space(swarm, known_indices)

    @typecheck
    def build_acq(X_pending: Float["b m"] | None) -> AcquisitionFunction:
        return qExpectedImprovement(
            model=gps,
            best_f=incumbent,
            sampler=sampler,
            objective=objective,
            X_pending=X_pending
            if X_pending is not None and X_pending.numel()
            else None,
        )

    candidates = _sequential_greedy_opt(
        build_acq=build_acq,
        evaluation_matrix=evaluation_matrix,
        max_batch_eval=max_batch_eval,
        batch_size=len(swarm),
    )
    if candidates.size(0) < len(swarm):
        candidates = torch.cat(
            [candidates, evaluation_matrix[: len(swarm) - candidates.size(0)]], dim=0
        )

    _apply_candidates_to_swarm(swarm, candidates, known_indices)
    return swarm


@typecheck
def qucb(
    swarm: Swarm,
    gps: ModelListGP,
    X_train: Float["n m"],  # noqa: ARG001 - kept for signature parity
    y_train: Float["n #obj"],
    seed: int,
    beta: float = 0.2,
    num_mc_samples: int = 256,
    max_batch_eval: int = 256,
    weights: list[float] | None = None,
) -> Swarm:
    """Move the swarm according to the batch Upper Confidence Bound policy.

    This function uses scalarized multi-objective optimization.

    Args:
        swarm: The particle swarm to update.
        gps: ModelListGP containing GP models for each objective.
        X_train: Training inputs (kept for signature parity).
        y_train: Training outputs for all objectives.
        seed: Random seed for the sampler.
        beta: Exploration-exploitation trade-off parameter.
        num_mc_samples: Number of MC samples for the acquisition function.
        max_batch_eval: Maximum batch size for discrete optimization.
        weights: Scalarization weights for objectives. If None, uses equal weights.

    Returns:
        Updated swarm with new particle positions.
    """
    # Get scalarization weights and create objective
    num_objectives = y_train.shape[-1]
    scalarization_weights = _get_scalarization_weights(num_objectives, weights)
    objective = LinearMCObjective(weights=scalarization_weights)

    sampler = _build_sampler(num_mc_samples, seed)
    known_indices = get_unique_indices(swarm.idx_explored)
    evaluation_matrix, _ = _prepare_search_space(swarm, known_indices)

    @typecheck
    def build_acq(X_pending: Float["b m"] | None) -> AcquisitionFunction:
        return qUpperConfidenceBound(
            model=gps,
            beta=beta,
            sampler=sampler,
            objective=objective,
            X_pending=X_pending
            if X_pending is not None and X_pending.numel()
            else None,
        )

    candidates = _sequential_greedy_opt(
        build_acq=build_acq,
        evaluation_matrix=evaluation_matrix,
        max_batch_eval=max_batch_eval,
        batch_size=len(swarm),
    )
    if candidates.size(0) < len(swarm):
        candidates = torch.cat(
            [candidates, evaluation_matrix[: len(swarm) - candidates.size(0)]], dim=0
        )

    _apply_candidates_to_swarm(swarm, candidates, known_indices)
    return swarm


__all__ = ["qpi", "qei", "qucb"]
