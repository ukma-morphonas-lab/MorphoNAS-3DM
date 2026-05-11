# MorphoNAS-3DM: A 3D Morphogenetic Neural Architecture Search

[![arXiv](https://img.shields.io/badge/arXiv-2507.13785-b31b1b.svg)](https://arxiv.org/abs/2507.13785)

MorphoNAS-3DM is a 3D extension of [MorphoNAS](https://arxiv.org/abs/2507.13785),
a morphogenetic neural architecture search system. Compact genomes encode
morphogen-reaction dynamics and threshold-based developmental rules; a single
progenitor cell grows a neural network through local chemical interactions on a
discrete grid.

The original MorphoNAS develops networks on a 2D grid. MorphoNAS-3DM lifts the
substrate into 3D and asks whether the extra spatial dimension helps. The
headline experiment in this repository (`experiment_2d_vs_3d`) is a matched
comparison between 2D and 3D substrates: identical genome-encoding, identical
fitness targets, identical random seeds — only the grid topology changes.

This repository contains the source code, experiment runners, and STUB configs
needed to reproduce the experiments. It is the public, scrubbed companion to
the diploma project.

## Repository layout

```
.
├── scripts/                                  Bash entry points for each experiment
│   ├── experimentA.sh
│   ├── experimentB.sh
│   └── experiment2DvsExperiment3D.sh
├── src/                                      All Python source
│   ├── experimentA.py / experimentA_analysis.py
│   ├── experimentB.py / experimentB_analysis.py
│   ├── experiment_2d_vs_3d.py                Headline 2D-vs-3D comparison
│   ├── experiment_runner.py                  Generic GA runner used by all experiments
│   ├── genome.py / genome_strategies.py      Genome encoding and mutation strategies
│   ├── grid.py                               2D/3D morphogen grid
│   ├── genetic_algorithm.py                  GA loop
│   ├── selection_strategies.py / convergence_strategies.py
│   ├── fitness_functions.py                  Graph-property and Gym fitness functions
│   ├── neural_propagation.py                 Forward pass for evolved controllers
│   ├── morphogen_display.py / neuron_graph_display.py / visualize_3d_genome.py
│   ├── regenerate_displays.py                Re-render plots from saved stats.json
│   └── generate_diploma_figures.py           Aggregate cross-run figures
├── experiments/                              Configs + results (results gitignored)
│   └── _Exp2Dvs3D/configs/STUB_2D.json
│   └── _Exp2Dvs3D/configs/STUB_3D.json
├── requirements.txt
└── README.md
```

Per-experiment STUB configs encode all GA hyperparameters and fitness targets.
The runners materialize per-run config files (`K01_2D_R01.json`, …) next to
the STUB and write artifacts to `experiments/<name>/results/<run>/stats.json`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10 or 3.13 are both known to work. Everything runs CPU-only.

## Experiments

Each experiment has a one-shot Bash entry point under `scripts/`. They each
create the venv, install dependencies, run the experiment, and post-process
the results. Run them from the project root:

```bash
# Headline contribution: matched 2D vs 3D comparison
bash scripts/experiment2DvsExperiment3D.sh

# Original MorphoNAS experiments
bash scripts/experimentA.sh           # Structural targeting (graph properties)
bash scripts/experimentB.sh           # CartPole RNN controller
```

### Experiment 2D vs 3D (`experiment_2d_vs_3d.py`)

The headline experiment. Generates a set of matched 2D/3D config pairs with
identical fitness targets, runs each one `--num-runs` times with the same
seeds, then performs a paired statistical comparison.

```bash
# 1) Generate 10 matched config pairs from the STUB configs
python src/experiment_2d_vs_3d.py --generate-configs --num-configs 10 --seed 42

# 2) Run all of them (10 pairs × 10 runs × {2D, 3D} = 200 runs)
python src/experiment_2d_vs_3d.py --run-experiments --num-runs 10 --seed 42

# 3) Report + plots (writes experiments/_Exp2Dvs3D/reports/)
python src/experiment_2d_vs_3d.py --analyze
```

Outputs a `report.json` (means, stds, t-test p-values per metric), comparison
boxplots, evaluations-to-threshold curves, topology scatter, and a per-K
success-rate bar chart.

### Experiment A (`experimentA.py`)

Evolves genomes that develop into predefined random graph configurations
(8–31 nodes). Reproduces the structural-targeting results from the original
MorphoNAS paper.

```bash
python src/experimentA.py --generate-configs --run-experiments \
    --seed=54210 --experiment-seed=65420
python src/regenerate_displays.py experiments/_ExpA_graph_properties/results/*/
```

### Experiment B (`experimentB.py`)

Evolves compact RNN controllers for CartPole. Reproduces the
functional-performance results from the original MorphoNAS paper.

```bash
python src/experimentB.py --run-experiments --experiment-seed=65420 --num-runs=100
python src/regenerate_displays.py experiments/_ExpB_RNN_controller/results/*/
python src/experimentB_analysis.py experiments/_ExpB_RNN_controller K01_cartpole
python src/experimentB_analysis.py experiments/_ExpB_RNN_controller K02_cartpole_min
```

## Reproducibility

- Random seeds are passed via `--seed` and `--experiment-seed`. The same seed
  in 2D and 3D drives the same target graph and the same GA initialization, so
  any difference between the two arms is attributable to the substrate.
- The `ExperimentRunner` skips a run when `stats.json` already exists for it.
  Pass `--force` to re-run.
- The reference machine for the original paper was an Apple M2 Pro with 96 GB
  RAM in CPU-only mode.

## Citation

If you use this repository or build on MorphoNAS / MorphoNAS-3DM, please cite
the preprint:

```bibtex
@misc{glybovets2025morphonas,
  title        = {MorphoNAS: Embryogenic Neural Architecture Search Through Morphogen-Guided Development},
  author       = {Mykola Glybovets and Sergii Medvid},
  year         = {2025},
  eprint       = {2507.13785},
  archivePrefix= {arXiv},
  primaryClass = {cs.NE},
  url          = {https://arxiv.org/abs/2507.13785}
}
```

## Issues

For bug reports or feature requests, please open an issue in this repository.
