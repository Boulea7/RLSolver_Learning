# 从单步翻转到一次训练

先按 [README](README.md) 安装依赖并验证两节点例子。下面在仓库根目录运行 Python，只走训练路径，便于单独检查输出。重复运行会使用相同的输出文件名。

```python
from config import DEFAULT_CONFIG
from src.algorithms.eco import ECOAlgorithm, create_eco_config
from src.utils.graph import generate_random_graph

config = create_eco_config(DEFAULT_CONFIG)
config.update(device="cpu", max_steps_per_episode=10)
graphs = [generate_random_graph(20, "BA", seed=i) for i in range(3)]
result = ECOAlgorithm(config).train(graphs, num_episodes=3)
print(result["episode_scores"], result["episode_best_scores"])
```

三回合最多产生 30 次交互，低于默认经验回放预热门槛。这个短实验用来检查流程，不能据此判断学习效果。对照两列输出，每一回合的最佳分数都应大于或等于结束分数。

## 读懂输出

| 默认路径 | 用途 |
| --- | --- |
| `models/ECO_final.pth` | 训练结束时的检查点，加载时要保持节点数和网络结构一致 |
| `results/ECO_train_results.json` | `mean_final_score` 是最后至多十回合的最佳分数均值，`training_time` 以秒计 |
| `results/ECO_training_curves.png` | 结束分数、最佳分数、步数和累计奖励 |

换用 [S2VAlgorithm](src/algorithms/s2v.py) 时同时换成 `create_s2v_config`，文件名前缀变为 `S2V`。评估阶段从每张测试图的最佳分数计算 `mean_score`、`best_score` 和 `std_score`。默认示例有模型尺寸和 JSON 序列化问题，详见 [README](README.md)。

## 设计对照实验

- 两个示例都使用训练种子 0–9 和测试种子 100–104，共 10 张训练图和 5 张测试图。图种子不会固定整个训练过程。比较奖励时保留同一批图，并记录各回合步数，S2V 重复选点可能导致提前结束。
- 在 [图工具](src/utils/graph.py) 中，BA 图用 `m` 控制新节点的连边数，ER 图用 `p` 控制连边概率。可将上面的生成调用换为 `generate_random_graph(20, "ER", p=0.2, seed=i)`。同一模块提供图文件读写、属性统计和 `visualize_graph`。
- [配置文件](config.py) 给出默认值，算法配置函数和示例中的 `config.update` 会覆盖部分参数。在创建算法实例前调整 `gamma`、`learning_rate` 或 `epsilon_decay_steps`。控制时长主要看回合数和 `max_steps_per_episode`。
- [DQN](src/agents/dqn.py) 使用 ε 贪婪探索、经验回放和目标网络。内存紧张时可减小图规模或 `replay_buffer_size`，同时核对 `replay_start_size` 和 `minibatch_size`，确保缓冲区能满足采样要求。
