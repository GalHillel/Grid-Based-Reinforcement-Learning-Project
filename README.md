# Grid-Based Reinforcement Learning

A Python coursework experiment comparing value iteration with known transition dynamics, model-based learning that estimates dynamics from experience, and model-free learning in a grid environment. The notebooks and scripts are complementary views of the experiment, not a general performance benchmark.

| Piece | Purpose |
| --- | --- |
| [`scripts/ValueIteration.py`](scripts/ValueIteration.py) | Value iteration implementation. This module defines the algorithm; it is not a standalone demo. |
| [`scripts/ModelBased.py`](scripts/ModelBased.py) | Model-based learning experiment. |
| [`scripts/ModelFree.py`](scripts/ModelFree.py) | Model-free learning experiment. |
| [`scripts/Results.py`](scripts/Results.py) | Comparison and result presentation. |
| [`notebooks/`](notebooks/) | Exploratory notebooks. |
| [`data/tests/instances.txt`](data/tests/instances.txt) | Checked-in experiment input. |

## Explore locally

From the repository root, use a Python virtual environment. The scripts/notebooks use NumPy, Matplotlib and pandas; Jupyter is needed only for notebooks. Run from the root because experiment paths are relative to it.

```bash
python -m pip install numpy matplotlib pandas
python scripts/ModelBased.py
python scripts/ModelFree.py
python scripts/Results.py
```

[`scripts/generateGrid.py`](scripts/generateGrid.py) is the separate grid generator. If you compare the algorithms, keep the grid, reward function and run budget fixed, record random seeds, and explain the difference between knowing the transition model and learning it. The classroom results do not establish that one method wins on other environments.
