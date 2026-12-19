# RLSolver Learning · MaxCut

简体中文 · [繁體中文](README.zh-TW.md) · [English](README.en.md) · [日本語](README.ja.md) · [Русский](README.ru.md)

这个基于 [RLSolver](https://github.com/Open-Finance-Lab/RLSolver) 的学习项目用最大割比较两种决策方式。自旋 ±1 表示节点所在分组，翻转节点会改变跨组的边。两种算法共用一个 DQN。下表中 Δ 是本步分数变化，n 是节点数，奖励按默认设置归一化。

| 算法 | 初始状态与动作 | 有效动作的奖励 |
| --- | --- | --- |
| [ECO](src/algorithms/eco.py) | 随机分组，可反复翻转同一节点 | `BLS` · max(Δ, 0) / n |
| [S2V](src/algorithms/s2v.py) | 全部从 +1 开始，每个节点只能翻转一次 | `DENSE` · Δ / n |

## 在仓库根目录验证一次翻转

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

两个节点之间只有一条权重为 1 的边。[SpinSystemEnvironment](src/environments/base.py) 只累加上三角中的正权边，再将自旋公式的结果除以 4，所以割开这条边得到 0.5 分，奖励为 0.25。再次选择同一节点会直接返回 −1 并结束回合。

## 训练入口与已知限制

```bash
python examples/run_eco.py
python examples/run_s2v.py
```

两个 CPU 示例都从 10 张 20 节点的 BA 图中抽样训练 100 回合。[Trainer](src/utils/train.py) 将权重写入 `models/`，训练记录和曲线写入 `results/`。缩短实验请改 `train(..., num_episodes=100)` 中的回合数。

**默认评估无法完整运行。** [DQNAgent](src/agents/dqn.py) 的输入和输出维度都取决于节点数。先将测试图的 50 改成 `config['num_train_nodes']`，以便加载权重。写入评估 JSON 前还需把 `solutions` 中的 NumPy 数组逐个用 `.tolist()` 转成列表。

用 `python -m pytest -q tests/test_basic.py` 查看异常。直接执行 [test_basic.py](tests/test_basic.py) 会捕获错误。默认配置的 `RewardSignal.BLS` 是枚举，直接创建环境时要传字符串 `"BLS"`。

下方的快速指南和贡献指南介绍换图、调参和验证方法。

[run_eco.py](examples/run_eco.py) · [run_s2v.py](examples/run_s2v.py) · [config.py](config.py) · [QUICKSTART.md](QUICKSTART.md) · [CONTRIBUTING.md](CONTRIBUTING.md)
