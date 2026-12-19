# RLSolver Learning · MaxCut

[简体中文](README.md) · [繁體中文](README.zh-TW.md) · English · [日本語](README.ja.md) · [Русский](README.ru.md)

This study project adapts [RLSolver](https://github.com/Open-Finance-Lab/RLSolver) to compare two ways of building a maximum cut. A spin (±1) assigns a node to one of two groups. Flipping it changes which edges cross the cut. Both variants use the same DQN. The table shows default rewards for a score change Δ on a graph of n nodes.

| Variant | Starting state and moves | Reward for a valid move |
| --- | --- | --- |
| [ECO](src/algorithms/eco.py) | Random spins, repeated flips allowed | `BLS` · max(Δ, 0) / n |
| [S2V](src/algorithms/s2v.py) | All spins start at +1, one flip per node | `DENSE` · Δ / n |

## Check one flip from the repository root

```bash
python -m pip install -r requirements.txt
```

```python
import networkx as nx
from src.environments.maxcut import MaxCutEnvironment

env = MaxCutEnvironment(nx.path_graph(2), {
    "reversible_spins": False, "reward_signal": "DENSE"
})
assert env.reset().shape == (2, 3)
_, reward, done, _ = env.step(0)
assert (env.calculate_score(), reward, done) == (0.5, 0.25, False)
_, reward, done, _ = env.step(0)
assert (reward, done) == (-1, True)
```

The two nodes share one edge of weight 1. [SpinSystemEnvironment](src/environments/base.py) sums positive edges in the upper triangle only and divides the spin expression by 4. Cutting this edge therefore scores 0.5 and earns 0.25. Selecting the same node again immediately returns −1 and ends the episode.

## Training examples and known limits

```bash
python examples/run_eco.py
python examples/run_s2v.py
```

Both CPU examples sample from ten 20-node BA graphs for 100 episodes. [Trainer](src/utils/train.py) writes weights to `models/` and training records and plots to `results/`. For a shorter run, lower the episode count in `train(..., num_episodes=100)`.

**Evaluation cannot finish as shipped.** Both input and output dimensions of [DQNAgent](src/agents/dqn.py) depend on the node count. Replace 50 in the test graph generator with `config['num_train_nodes']` to load the weights. Before writing evaluation JSON, also convert each NumPy array in `solutions` with `.tolist()`.

Run `python -m pytest -q tests/test_basic.py` to see exceptions. Running [test_basic.py](tests/test_basic.py) directly catches errors. The default `RewardSignal.BLS` is an enum. Pass the string `"BLS"` when constructing the environment directly.

The two guides below cover graph selection, tuning and checks in Simplified Chinese.

[run_eco.py](examples/run_eco.py) · [run_s2v.py](examples/run_s2v.py) · [config.py](config.py) · [QUICKSTART.md](QUICKSTART.md) · [CONTRIBUTING.md](CONTRIBUTING.md)
