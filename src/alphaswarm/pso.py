"""Main module for the Particle Swarm Optimisation algorithm."""

import json
import logging
import os
import time
from collections import namedtuple
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytorch_lightning as pl
import torch
from torch import Tensor

from alphaswarm.acqf.registry import acqf_manager, algos_mapping
from alphaswarm.configs import PSOBenchmarkConfig, PSOExperimentConfig
from alphaswarm.models import gp
from alphaswarm.objective_functions import MultiObjective, SingleObjective
from alphaswarm.swarms import Swarm
from alphaswarm.utils.tensor_types import Float, typecheck
from alphaswarm.utils.utils import normalise_features

tkwargs = {
    "dtype": torch.double,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
}


class PSO:
    """Particle Swarm Optimisation class."""

    @typecheck
    def __init__(self, config: PSOBenchmarkConfig | PSOExperimentConfig) -> None:
        """Initialisation of the optimisation from a config."""
        self.log = logging.getLogger(__name__)  # init logger
        self.config = config
        self.gp_config = self.config.model_config  # GP model configuration

        self.X_features: Float["n m"] = Tensor(config.X_features).double()
        self.X_norm = normalise_features(self.X_features)  # normalise features

        self.dim = self.X_norm.shape[1]  # number of features
        algo_name = config.algo.lower()
        self.algo = algos_mapping[algo_name]  # algorithm to update the swarm
        requires_pso_params = algo_name in {"canonical-pso", "alpha-pso"}
        raw_pso_params = config.pso_params or {}
        self.pso_params = (
            namedtuple("PSOParams", raw_pso_params.keys())(**raw_pso_params)
            if requires_pso_params
            else None
        )

        if isinstance(config, PSOBenchmarkConfig):
            self.log.info("Initialising benchmark experiment")
            self._init_benchmark_params()  # if benchmarking, initialise the params

        # Set random seed
        pl.seed_everything(self.config.seed, verbose=False)
        self.log.info(f"Global random seed set to {self.config.seed}")

        # GPU check
        if torch.cuda.is_available():
            self.log.info("GPU available")
            self.log.info(f"Running on {torch.cuda.get_device_name()}")
        else:
            self.log.warning("Running on CPU, runtime may be slower")

        # Initialise the swarm
        self.swarm = Swarm(
            dim=self.dim,
            n_particles=self.config.n_particles,
            init_method=self.config.init_method,
            X_norm=self.X_norm,
        )
        self.swarm.init_particles()  # initialise particles
        self.log.info(f"Swarm initialised with {config.n_particles} particles")
        self.log.info(f"Initial positions set with {config.init_method}")
        self.log.info(f"Optimisation algorithm: {algo_name}")

    def _init_benchmark_params(self) -> None:
        """Initialise the parameters for the benchmark experiments."""
        self.y_target: Float["n #obj"] = Tensor(
            self.config.y_target
        ).double()  # target values (single or multi-objective)

        self.n_iter = self.config.n_iter  # maximum number of iterations

        self.obj_func = (
            self.config.objective_function
        )  # function to evaluate the objective function
        self.obj_func_params = (
            self.config.obj_func_params
        )  # parameters of the objective function

        # Objective function
        noise = self.obj_func_params.pop("noise", 0.0)

        obj_func_mapping: dict[str, Callable[..., Any]] = {}

        y_target = self.y_target
        if y_target.ndim == 2 and y_target.shape[1] == 1:  # noqa: PLR2004
            y_single = y_target.squeeze(1)
        elif y_target.ndim == 1:
            y_single = y_target
        else:
            y_single = None

        if y_single is not None:
            single_obj = SingleObjective(self.X_norm, y_single, noise=noise)
            obj_func_mapping["single"] = single_obj.single_objective
        elif self.config.objective_function == "single":
            raise ValueError(
                "Objective function 'single' requires exactly one objective column."
            )

        if y_target.ndim == 2:  # noqa: PLR2004
            multi_obj = MultiObjective(self.X_norm, y_target, noise=noise)
            obj_func_mapping["weighted_sum"] = multi_obj.weighted_sum
        elif self.config.objective_function != "single":
            raise ValueError(
                "Multi-objective functions require at least two objective columns."
            )

        if self.config.objective_function == "single":
            self.obj_func_params = {}

        try:
            self.objective_function = obj_func_mapping[self.config.objective_function]
        except KeyError as exc:
            raise ValueError(
                f"Objective function '{self.config.objective_function}' is not "
                "supported for the provided configuration."
            ) from exc

    def _init_suggest(self) -> None:
        """Initial setup for the suggest method."""
        if not isinstance(self.config, PSOExperimentConfig):
            self.log.error(
                "Suggest method only available for PSOExperimentConfig config."
            )
            return

        if self.config.iteration_number > 1:
            for i in range(1, self.config.iteration_number):
                suggestions_file = os.path.join(
                    self.config.pso_suggestions_path,
                    self.config.pso_suggestions_format.format(i),
                )
                if not os.path.isfile(suggestions_file):
                    self.log.warning(f"Suggestions file {suggestions_file} not found.")

        if not os.path.exists(self.config.experimental_data_path):
            os.makedirs(self.config.experimental_data_path)
            self.log.info(f"Created folder {self.config.experimental_data_path}")

    def suggest(self) -> None:
        """Suggest the next experiments to run."""
        self._init_suggest()  # initial setup for the suggest method

        self.log.info("Starting the optimisation process")
        self.log.info(f"Chemical space size: {self.X_norm.shape[0]}")
        self.log.info(f"Number of features: {self.X_norm.shape[1]}")
        self.log.info(f"Objectives: {self.config.objective_columns}")
        self.log.info(f"Method: {self.config.algo}")
        self.log.info(f"Number of particles: {self.config.n_particles}")

        # Initialisation step for iteration_number = 1
        if self.config.iteration_number == 1:
            # one-off bootstrap -> done
            self._write_initial_suggestions()
            return

        training_files = self._collect_training_files()
        Xs_train, ys_train = self._load_training_tensors(training_files)

        self._bootstrap_swarm_state(Xs_train[0], ys_train[0])
        gps, X_train, y_train = self._train_initial_gps()

        self._iterative_optimisation(gps, X_train, y_train, Xs_train, ys_train)
        self._write_final_suggestions()

    def _write_initial_suggestions(self) -> None:
        """Write the initial suggestions (iteration 1) to a file."""
        file_path = os.path.join(
            self.config.pso_suggestions_path,
            self.config.pso_suggestions_format.format("1"),
        )
        if os.path.isfile(file_path):
            self.log.error(f"Suggestions file {file_path} already exists.")
            return

        suggestions = self.swarm.idx_explored[0]
        df = self.config.raw_df.iloc[suggestions]
        os.makedirs(self.config.pso_suggestions_path, exist_ok=True)
        df.to_csv(file_path, index=False)
        self.log.info(f"Initial {len(df)} suggestions -> {file_path}")

    # 2. gather & validate training files
    def _collect_training_files(self) -> list[str]:
        """Collect and validate the experimental training files."""
        training_files: list[str] = []
        for i in range(1, self.config.iteration_number):
            path = os.path.join(
                self.config.experimental_data_path,
                self.config.experimental_data_format.format(i),
            )
            if not os.path.exists(path):
                self.log.critical(f"Missing experimental data file {path}.")
                raise FileNotFoundError(path)
            training_files.append(path)
        return training_files

    def _load_training_tensors(
        self, files: list[str]
    ) -> tuple[list[Float["n m"]], list[Float["n #obj"]]]:
        """Load training data from CSV files and return tensors."""
        dfs = [pd.read_csv(f) for f in files]

        drop_cols = (
            ["rxn_id"]
            + self.config.objective_columns
            + (self.config.exclude_columns or [])
        )
        Xs_train = [
            Tensor(df.drop(columns=drop_cols).values).to(**tkwargs) for df in dfs
        ]
        ys_train = [
            Tensor(df[self.config.objective_columns].values).to(**tkwargs) for df in dfs
        ]

        for i, X in enumerate(Xs_train):
            if X.shape[0] != self.config.n_particles:
                self.log.critical(
                    f"Iteration {i + 1}: expected {self.config.n_particles} "
                    f"rows, got {X.shape[0]}"
                )
                raise ValueError("Mismatch between swarm size and training rows.")
        return Xs_train, ys_train

    def _bootstrap_swarm_state(self, X0: Float["n m"], y0: Float["n #obj"]) -> None:
        """Bootstrap the swarm state with initial positions and scores."""
        scores = y0.sum(dim=1)  # TODO: adapt it to any scalarisation
        self.swarm.scores.append(scores)
        self.swarm.raw_scores.append(y0)

        best_idx = scores.argmax()
        self.swarm.global_best = scores[best_idx].item()
        self.swarm.global_best_position = X0[best_idx].to(**tkwargs)

        for idx, p in enumerate(self.swarm.particles):
            p.pbest_score = scores[idx].item()

        self.log.info(
            f"Step 0 (initialisation) - best score {self.swarm.global_best:.2f}"
        )

    def _train_initial_gps(self):
        """Train GPs with initial positions and scores."""
        X_train = self.swarm.positions.detach().clone().to(**tkwargs)
        y_train = self.swarm.raw_scores[0].detach().clone().to(**tkwargs)
        gps, _ = gp.get_trained_gp(X_train, y_train, model_config=self.gp_config)
        return gps, X_train, y_train

    def _iterative_optimisation(
        self,
        gps,
        X_train: Float["n m"],
        y_train: Float["n #obj"],
        Xs_train: list[Float["n m"]],
        ys_train: list[Float["n #obj"]],
    ) -> None:
        """Iteratively optimise the swarm based on experimental results."""
        for k in range(1, self.config.iteration_number + 1):
            algo_kwargs = {
                "swarm": self.swarm,
                "gps": gps,
                "X_train": X_train,
                "y_train": y_train,
                "seed": self.config.seed,
                "iteration": k,
            }
            if self.pso_params is not None:
                algo_kwargs["pso_params"] = self.pso_params

            self.swarm = acqf_manager(self.algo, **algo_kwargs)
            self.swarm.update_idx_explored()

            # break when we have generated the last plate’s suggestions
            if k + 1 == self.config.iteration_number:
                break

            # update with experimental results from plate k
            self._update_from_experiment(k, Xs_train[k], ys_train[k])
            X_train = torch.cat((X_train, Xs_train[k]))
            y_train = torch.cat(
                (y_train, self.swarm.raw_scores[k].detach().clone().to(**tkwargs))
            )
            gps, _ = gp.get_trained_gp(X_train, y_train, model_config=self.gp_config)

    def _update_from_experiment(
        self, k: int, _X_i: Float["n m"], y_i: Float["n #obj"]
    ) -> None:
        """Update the swarm state with experimental results from plate k."""
        scores = y_i.sum(dim=1)
        self.swarm.scores.append(scores)
        self.swarm.raw_scores.append(y_i)

        for idx, particle in enumerate(self.swarm.particles):
            score = scores[idx].item()
            if score >= particle.pbest_score:
                particle.pbest = particle.position
                particle.pbest_score = score
            if score >= self.swarm.global_best:
                self.swarm.global_best_position = particle.position
                self.swarm.global_best = score
        self.log.info(f"Step {k} - best score {self.swarm.global_best:.2f}")

    def _write_final_suggestions(self) -> None:
        """Write the final suggestions to a CSV file."""
        suggestions = self.swarm.idx_explored[-1]
        self.log.info(
            f"Iteration {self.config.iteration_number} - {len(suggestions)} suggestions"
        )
        self.log.info(f"Saving suggestions to {self.config.pso_suggestions_path}")

        df = self.config.raw_df.iloc[suggestions]
        file_path = os.path.join(
            self.config.pso_suggestions_path,
            self.config.pso_suggestions_format.format(self.config.iteration_number),
        )
        df.to_csv(file_path, index=False)
        self.log.info(
            f"Iteration {self.config.iteration_number}: {len(df)} suggestions "
            f"-> {file_path}"
        )

    def optimise(self) -> None:
        """Optimise the objective function."""
        # Compute scores of the initial positions
        scores, raw_scores = self.objective_function(
            self.swarm.positions.detach().cpu(), **self.obj_func_params
        )
        self.swarm.scores.append(scores)  # log the scores
        self.swarm.raw_scores.append(raw_scores)  # log the raw_scores

        global_best_idx = scores.argmax()
        self.swarm.global_best = scores[global_best_idx].item()
        self.swarm.global_best_position = self.swarm.positions[global_best_idx]
        self.log.info(
            f"Step 0 (initialisation) - Swarm best score: {self.swarm.global_best:.2f}"
        )

        # Train GPs models with initial positions and raw scores
        X_train = self.swarm.positions.detach().clone().to(**tkwargs)
        y_train = self.swarm.raw_scores[0].detach().clone().to(**tkwargs)
        gps, _ = gp.get_trained_gp(X_train, y_train, model_config=self.gp_config)

        # Main loop
        for k in range(1, self.n_iter):
            # Move the swarm
            algo_kwargs = {
                "swarm": self.swarm,
                "gps": gps,
                "X_train": X_train,
                "y_train": y_train,
                "seed": self.config.seed,
                "iteration": k,
            }
            if self.pso_params is not None:
                algo_kwargs["pso_params"] = self.pso_params

            self.swarm = acqf_manager(self.algo, **algo_kwargs)
            self.swarm.update_idx_explored()
            # Update the scores of the swarm
            self.update_swarm_scores()

            self.log.info(f"Step {k} - Swarm best score: {self.swarm.global_best:.2f}")

            # Update training data for gp and retrain the model
            X_train = torch.cat((X_train, self.swarm.positions))
            y_train = torch.cat(
                (y_train, self.swarm.raw_scores[k].detach().clone().to(**tkwargs))
            )

            gps, _ = gp.get_trained_gp(X_train, y_train, model_config=self.gp_config)

        self._save_benchmark_results()
        self.log.info("Optimisation done!")

    def _save_benchmark_results(self) -> None:
        """Persist benchmark results (scores, positions, summary) to disk.

        Writes the following files into
        ``<results_path>/<algo>_seed<seed>_<timestamp>/``:

        - ``scores.csv`` – long-format aggregated score per (iteration, particle)
        - ``raw_scores.csv`` – per-objective raw score per (iteration, particle)
        - ``global_best.csv`` – best score seen at each iteration
        - ``final_positions.csv`` – final normalised particle positions
        - ``summary.json`` – metadata (algo, seed, n_iter, n_particles, best, ...)
        """
        if not isinstance(self.config, PSOBenchmarkConfig):
            return  # suggest() already writes its own CSVs per plate

        timestamp = time.strftime("%Y%m%d-%H%M%S")
        run_name = f"{self.config.algo}_seed{self.config.seed}_{timestamp}"
        run_dir = Path(self.config.results_path) / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

        scores_rows: list[dict[str, Any]] = []
        for k, scores in enumerate(self.swarm.scores):
            for p_idx, s in enumerate(scores.detach().cpu().tolist()):
                scores_rows.append({"iteration": k, "particle": p_idx, "score": s})
        pd.DataFrame(scores_rows).to_csv(run_dir / "scores.csv", index=False)

        raw_rows: list[dict[str, Any]] = []
        for k, raw in enumerate(self.swarm.raw_scores):
            raw_cpu = raw.detach().cpu()
            for p_idx in range(raw_cpu.shape[0]):
                row: dict[str, Any] = {"iteration": k, "particle": p_idx}
                for j, y_name in enumerate(self.config.y_columns):
                    row[y_name] = raw_cpu[p_idx, j].item()
                raw_rows.append(row)
        pd.DataFrame(raw_rows).to_csv(run_dir / "raw_scores.csv", index=False)

        global_best_rows = [
            {"iteration": k, "best_score": float(scores.max().item())}
            for k, scores in enumerate(self.swarm.scores)
        ]
        pd.DataFrame(global_best_rows).to_csv(run_dir / "global_best.csv", index=False)

        final_positions = self.swarm.positions.detach().cpu().numpy()
        pos_cols = [f"f{i}" for i in range(final_positions.shape[1])]
        pd.DataFrame(final_positions, columns=pos_cols).to_csv(
            run_dir / "final_positions.csv", index=False
        )

        summary: dict[str, Any] = {
            "algo": self.config.algo,
            "seed": self.config.seed,
            "n_iter": self.config.n_iter,
            "n_particles": self.config.n_particles,
            "init_method": self.config.init_method,
            "objective_function": self.config.objective_function,
            "y_columns": self.config.y_columns,
            "global_best": float(self.swarm.global_best),
            "global_best_position": self.swarm.global_best_position.detach()
            .cpu()
            .tolist(),
            "timestamp": timestamp,
        }
        with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        self.log.info(f"Benchmark results saved to {run_dir.resolve()}")

    def update_swarm_scores(self) -> None:
        """Update the scores of the swarm particles."""
        scores = []
        raw_scores = []

        for particle in self.swarm.particles:
            # Evaluate the objective function for the current particle position
            particle_score, particle_raw_score = self.objective_function(
                particle.position.unsqueeze(0).detach().cpu(), **self.obj_func_params
            )
            particle_score = particle_score.item()
            particle_raw_score = particle_raw_score.squeeze().tolist()

            # Evaluate the objective function for the personal best position
            pbest_score, _ = self.objective_function(
                particle.pbest.unsqueeze(0).detach().cpu(), **self.obj_func_params
            )

            # Update scores
            scores.append(particle_score)
            raw_scores.append(particle_raw_score)

            # Update personal best if the current score is better
            if particle_score >= pbest_score:
                particle.pbest = particle.position

            # Update global best if the current score is better
            if particle_score >= self.swarm.global_best:
                self.swarm.global_best_position = particle.position
                self.swarm.global_best = particle_score

        self.swarm.scores.append(Tensor(scores))
        self.swarm.raw_scores.append(Tensor(raw_scores))
