<div align="center">
  <img src="assets/alphaswarm-logo.svg" alt="AlphaSwarm Logo" style="max-width:100%; height:auto;" width="300"/>
</div>

# AlphaSwarm: ML-guided Particle Swarm Optimisation for Chemical Reaction Conditions

<div align="center">

<table>
<tr>
<td align="center" valign="middle" width="220">
<a href="https://doi.org/10.1016/j.chempr.2026.103035"><img src="assets/chem.jpg" alt="Graphical abstract — Chem (2026)" width="200"/></a>
</td>
<td valign="middle" width="560">

<h3><a href="https://doi.org/10.1016/j.chempr.2026.103035">Swarm intelligence for chemical reaction optimization</a></h3>

<b>Rémi Schlama · Joshua W. Sin · Ryan P. Burwood · Kurt Püntener · Raphael Bigler · Philippe Schwaller</b>

<sub><i>Chem</i> · 2026 · Article&nbsp;103035 · <a href="https://doi.org/10.1016/j.chempr.2026.103035"><code>10.1016/j.chempr.2026.103035</code></a></sub>

<a href="https://doi.org/10.1016/j.chempr.2026.103035"><img src="https://img.shields.io/badge/%F0%9F%93%96%20%20Read%20the%20paper%20%20%E2%86%92-a01c2c?style=for-the-badge" alt="Read the paper"/></a>

</td>
</tr>
</table>

</div>

[![Python Version](https://img.shields.io/badge/python-3.12%2B-blue?style=flat-square.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-blue)](https://opensource.org/licenses/MIT)
[![bear-ified](https://raw.githubusercontent.com/beartype/beartype-assets/main/badge/bear-ified.svg)](https://beartype.readthedocs.io)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.chempr.2026.103035-blue.svg?style=flat)](https://doi.org/10.1016/j.chempr.2026.103035)
[![arXiv](https://img.shields.io/badge/arXiv-2509.11798-b31b1b.svg?style=flat)](https://arxiv.org/abs/2509.11798)
[![Linting: Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/charliermarsh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)


<div align="center">
  <img src="assets/alpha-pso.png" style="max-width:100%; height:auto;"/>
</div>

## About

**AlphaSwarm** is an ML-guided particle swarm optimisation (PSO) framework for the multi-objective optimisation of chemical reaction conditions. It couples physically intuitive swarm dynamics with Gaussian-process surrogates to efficiently navigate vast, mixed continuous/categorical reaction spaces, and supports both *in silico* benchmarking against high-throughput-experimentation (HTE) datasets and closed-loop experimental campaigns. The methodology and results are described in our paper published open access in *[Chem](https://doi.org/10.1016/j.chempr.2026.103035)* (2026).

### Table of contents

- [🚀 Installation](#-installation)
- [⚡ Quickstart](#-quickstart)
- [📖 Usage](#-usage)
  - [🖥️ Benchmark](#️-benchmark)
  - [🧪 Experimental campaign](#-experimental-campaign)
  - [Package structure](#package-structure)
- [🛠️ Development details](#️-development-details)
- [💬 Questions and support](#-questions-and-support)
- [📚 How to cite](#-how-to-cite)
- [📄 License](#-license)


## 🚀 Installation

> Install [uv](https://github.com/astral-sh/uv) with the command
>```bash
>pipx install uv
>```

Create the environment with the following command
```bash
uv sync
```
and activate the environment
```bash
source .venv/bin/activate
```
Alternatively, you can use [conda](https://docs.conda.io/projects/conda/en/latest/index.html) / [mamba](https://mamba.readthedocs.io/en/latest/index.html) to create the environment and install all required packages (installation used for all benchmarks and experiments):

```bash
git clone https://github.com/schwallergroup/alphaswarm.git
cd alphaswarm
conda env create -f environment.yml
# mamba env create -f environment.yml
python -m pip install -e .
```

## ⚡ Quickstart

After installation, save the following as `quickstart.toml` — it points at one of the virtual-experiment CSVs shipped in [`data/benchmark/`](data/benchmark/):

```toml
file_path = "data/benchmark/ni_suzuki_virtual_benchmark.csv"
y_columns = ["AP yield", "AP selectivity"]
exclude_columns = ["ligand", "solvent", "precursor", "base", "cosolvent"]

seed = 42
n_iter = 3
n_particles = 24
init_method = "sobol"
algo = "alpha-pso"

objective_function = "weighted_sum"
results_path = "results"  # where per-run CSVs + summary.json are written

[pso_params]
c_1 = 1.0
c_2 = 1.0
c_a = 1.0
w = 1.0
n_particles_to_move = [0, 0]

[obj_func_params]
weights = [1.0, 1.0]
noise = 0.0

[model_config]
kernel = "MaternKernel"
kernel_params = "default"
training_iter = 1000
```

Then launch a 3-iteration, 24-particle `alpha-pso` run against the Ni-Suzuki virtual benchmark:

```bash
alphaswarm benchmark quickstart.toml
```

Results are logged to the terminal and persisted to `results/<algo>_seed<seed>_<timestamp>/` as five files: `scores.csv`, `raw_scores.csv`, `global_best.csv`, `final_positions.csv`, and `summary.json`. See [📖 Usage](#-usage) for every available option and for the experimental-campaign workflow.


## 📖 Usage

### 🖥️ Benchmark

To run a benchmark, define a configuration file, e.g. `benchmark.toml`:

```toml
file_path = "data/benchmark/ni_suzuki_virtual_benchmark.csv"  # Path to the dataset with features and target
y_columns = ["AP yield", "AP selectivity"]  # Columns containing the objectives values
exclude_columns = ["ligand", "solvent", "precursor", "base", "cosolvent"]  # (Optional) Columns to exclude from the feature set used for modelling, usually contains text data

seed = 42  # Seed for reproducibility
n_iter = 3  # Number of iterations
n_particles = 24  # Number of particles (batch size)
init_method = "sobol"  # Initialisation method (random, sobol, LHS, halton)
algo = "alpha-pso"  # Algorithm to use (canonical-pso, alpha-pso, qnehvi, sobol, qei, qpi, qucb)

[pso_params]  # only for (canonical-pso, alpha-pso)
c_1 = 1.0  # Cognitive parameter
c_2 = 1.0  # Social parameter
c_a = 1.0  # ML parameter
w = 1.0  # Inertia parameter
n_particles_to_move = [0, 0]  # Number of particles to move directly to ML predictions at each iteration after initialisation (list size = iteration_number - 1)

objective_function = "weighted_sum"  # Objective function to use (weighted_sum, weighted_power, ...)
results_path = "results"  # (Optional) Directory where the per-run results folder is written (default: "results")

[obj_func_params]
weights = [1.0, 1.0]  # Weights for the weighted sum objective function
noise = 0.0  # Noise to add to the objectives

[model_config]
kernel = "MaternKernel"  # Kernel to use (MaternKernel, KMaternKernel)
kernel_params = "default"  # Kernel parameters
training_iter = 1000  # Number of iterations for training
```

Then, run the benchmark with the following command:

```bash
alphaswarm benchmark benchmark.toml
```

Each run creates a subfolder `<results_path>/<algo>_seed<seed>_<timestamp>/` containing:

| File                  | Contents                                                                                          |
| :-------------------- | :------------------------------------------------------------------------------------------------ |
| `scores.csv`          | Long-format aggregated (scalarised) score per (iteration, particle).                              |
| `raw_scores.csv`      | Per-objective raw scores per (iteration, particle), one column per entry in `y_columns`.          |
| `global_best.csv`     | Best aggregated score seen at each iteration (convergence curve).                                 |
| `final_positions.csv` | Final particle positions in the *normalised* feature space, one row per particle.                 |
| `summary.json`        | Run metadata: algorithm, seed, `n_iter`, `n_particles`, `y_columns`, best score and position.     |


### 🧪 Experimental campaign

To run an experimental campaign, you need a chemical space file (`.csv`) that contains your reaction features. This file must also include a column named `rxn_id` for the reaction identifiers.

If your file includes non-feature columns describing reaction conditions (e.g., catalyst, base, solvent), you must list them in the configuration file under the `exclude_columns` parameter. This ensures they are excluded from the model's feature set. The config files used in the manuscript accompanying this repository can be found in the [/configs](data/experimental_campaigns/pso_suzuki/configs) directory.

An example of a configuration file is shown below:

> [!WARNING]
> The chemical space features for the experimental campaign must be **normalised** between 0 and 1.
> Normalisation can be done with the [`normalise_features(...)`](src/alphaswarm/utils/utils.py) function.

```toml
chemical_space_file = "data/experimental_campaigns/example/chemical_space.csv"  # Path to the chemical space
exclude_columns = ["ligand", "solvent", "precursor", "base"]  # (Optional) Columns to exclude from the input features, usually columns containing text data (rxn_id is automatically excluded)

iteration_number = 1  # Number of iterations (1 for the initialisation)

seed = 42  # Random seed for reproducibility
n_particles = 96  # Number of particles (batch size)
init_method = "sobol"  # Initialisation method (random, sobol, LHS, halton)
algo = "alpha-pso"  # Algorithm to use (canonical-pso, alpha-pso, qnehvi, sobol, qei, qpi, qucb)

[pso_params]  # only for (canonical-pso, alpha-pso)
c_1 = 1.0  # Cognitive parameter
c_2 = 1.0  # Social parameter
c_a = 1.0  # ML parameter
w = 1.0  # Inertia parameter
n_particles_to_move = [0]  # Number of particles to move directly to ML predictions at each iteration after initialisation (list size = iteration_number - 1)

objective_columns = ["AP yield", "AP selectivity"]  # Columns specifying the objectives

# Suggestions path/file format
pso_suggestions_path = "data/experimental_campaigns/example/pso_plate_suggestions"  # output path for the PSO suggestions
pso_suggestions_format = "PSO_plate_{}_suggestions.csv"  # file format of the PSO suggestions
# Experimental/Training data path/file format
experimental_data_path = "data/experimental_campaigns/example/pso_training_data"  # path to the experimental data
experimental_data_format = "PSO_plate_{}_train.csv"  # file format of the training data

[model_config]
kernel = "MaternKernel"  # Kernel to use (MaternKernel, KMaternKernel)
kernel_params = "default"  # Kernel parameters
training_iter = 1000  # Number of iterations for training
```

Then, run the experimental campaign with the following command:

```bash
alphaswarm experimental experimental.toml
```

### Package structure
The package is structured as follows:

<details>
    <summary>📁<b>alphaswarm/</b></summary>
    <pre>
    ├── LICENSE  # MIT License file
    ├── README.md  # Installation and usage instructions
    |── tox.ini  # Configuration file for tox (testing)
    ├── pyproject.toml  # Project configuration file
    ├── environment.yml # Configuration file for conda environment
    ├── <b>data/</b>
    │   ├── <b>benchmark/</b>  # Contains the virtual experiments for benchmarking
    │   │   ├── buchwald_virtual_benchmark.csv
    │   │   ├── ni_suzuki_virtual_benchmark.csv
    │   │   ├── sulfonamide_virtual_benchmark.csv
    │   │   └── <b>experimental_data/</b>  # Contains the experimental data for training emulators
    │   │       ├── buchwald_train_data.csv
    │   │       ├── ni_suzuki_train_data.csv
    │   │       └── sulfonamide_train_data.csv
    │   ├── <b>experimental_campaigns/</b>
    │   │   └── pso_suzuki/  # Example of an experimental campaign
    │   │       ├── <b>chemical_spaces/</b>  # Contains the chemical spaces
    │   │       │   └── pso_suzuki_chemical_space.csv
    │   │       ├── <b>configs/</b>  # Contains the config .toml files use to obtain experimental suggestions
    │   │       │   ├── pso_suzuki_iter_1.toml
    │   │       │   ...
    │   │       ├── <b>pso_plate_suggestions/</b>  # Contains the experimental suggestions
    │   │       |   ├── PSO_suzuki_plate_1_suggestions.csv
    │   │       |   ...
    │   │       └── <b>pso_training_data/</b>  # Contains the training data (experimental results)
    │   │           ├── PSO_suzuki_plate_1_train.csv
    │   │           ...
    │   │── <b>HTE_datasets/</b> # Contains the experimental HTE datasets in SURF format
    │   │   ├── pd_sulfonamide_SURF.csv
    │   │   └── pd_suzuki_SURF.csv
    ├── <b>src/</b>
    │   └── <b>alphaswarm/</b>
    │       ├── __about__.py
    │       ├── __init__.py
    │       ├── cli.py  # Command line interface tools
    │       ├── configs.py  # Configurations for benchmark and experimental campaigns
    │       ├── metrics.py  # Metrics for the benchmark
    │       ├── objective_functions.py  # Objective functions for the benchmark
    │       ├── pso.py  # Main PSO algorithm
    │       ├── swarms.py  # Particle and Swarm classes
    │       ├── <b>acqf/</b>  # Acquisition functions
    │       │   ├── acqf.py
    │       │   └── acqfunc.py
    │       ├── <b>models/</b>  # Surrogate models
    │       │   └── gp.py  # Gaussian Process models
    │       └── <b>utils/</b>
    │           ├── logger.py  # Logger for the package
    │           ├── moo_utils.py  # Utilities for multi-objective optimisation
    │           ├── tensor_types.py  # Type definitions for tensors
    │           └── utils.py  # General utilities
    └── <b>tests/</b>  # Contains all the unit tests
    </pre>
</details>

All data is stored in the [data/](data/) directory. The [benchmark/](data/benchmark/) directory contains the virtual experiments used for benchmarking. The [experimental_campaigns/](data/experimental_campaigns/) directory contains the chemical spaces and the experimental data for the experimental campaigns.


## 🛠️ Development details

<details>
  <summary>See developer instructions</summary>


To install the package with its test dependencies, run either:

```bash
pip install -e ".[test]"
```

or, with [uv](https://github.com/astral-sh/uv) and PEP 735 dependency groups:

```bash
uv sync --group test
```

To run style checks:

```bash
uv pip install pre-commit
pre-commit run -a
```

### Run style checks, coverage, and tests

[Ruff](https://github.com/astral-sh/ruff) is used for linting and type checking. To run the tests, use the following command:

```bash
ruff check src/ --fix
```

To test:

```bash
uv pip install tox
python -m tox -r -e py312
```

Tensor shapes can be checked using [jaxtyping](https://github.com/patrick-kidger/jaxtyping). To check the shapes, set the `TYPECHECK` environment variable to `1` and run code normally:

```bash
export TYPECHECK=1
```

</details>

## 💬 Questions and support

- **Bug reports and feature requests:** please open an issue on the [GitHub issue tracker](https://github.com/schwallergroup/alphaswarm/issues).
- **Questions about the method:** consult the [paper](https://doi.org/10.1016/j.chempr.2026.103035) or start a thread in [GitHub Discussions](https://github.com/schwallergroup/alphaswarm/discussions).
- **Academic enquiries:** contact the corresponding author listed in the publication.


## 📚 How to cite

If you use AlphaSwarm in your research, please cite our paper published open access in *Chem*:

> Schlama, R.; Sin, J. W.; Burwood, R. P.; Püntener, K.; Bigler, R.; Schwaller, P. *Swarm intelligence for chemical reaction optimization*. **Chem** **2026**, 103035. [https://doi.org/10.1016/j.chempr.2026.103035](https://doi.org/10.1016/j.chempr.2026.103035)

BibTeX:

```bibtex
@article{schlamaSwarmIntelligenceChemical2026,
  title = {Swarm Intelligence for Chemical Reaction Optimization},
  author = {Schlama, Rémi and Sin, Joshua W. and Burwood, Ryan P. and Püntener, Kurt and Bigler, Raphael and Schwaller, Philippe},
  date = {2026-04-17},
  journaltitle = {Chem},
  volume = {0},
  number = {0},
  publisher = {Elsevier},
  issn = {2451-9294, 2451-9308},
  doi = {10.1016/j.chempr.2026.103035},
  url = {https://www.cell.com/chem/abstract/S2451-9294(26)00101-4},
}
```


## 📄 License

Released under the [MIT License](LICENSE). If you use AlphaSwarm in your work, please also [cite our paper](#-how-to-cite).

