# RLSolver Learning · MaxCut

[简体中文](README.md) · 繁體中文 · [English](README.en.md) · [日本語](README.ja.md) · [Русский](README.ru.md)

這個以 [RLSolver](https://github.com/Open-Finance-Lab/RLSolver) 為基礎的教學專案用最大割比較兩種決策方式。自旋 ±1 表示節點所屬群組，翻轉節點會改變跨組的邊。兩種演算法共用同一套 DQN。下表的 Δ 是這一步的分數變化，n 是節點數，獎勵採用預設的正規化方式。

| 演算法 | 初始狀態與動作 | 有效動作的獎勵 |
| --- | --- | --- |
| [ECO](src/algorithms/eco.py) | 隨機分組，可重複翻轉同一節點 | `BLS` · max(Δ, 0) / n |
| [S2V](src/algorithms/s2v.py) | 所有節點從 +1 開始，每個節點只能翻轉一次 | `DENSE` · Δ / n |

## 在專案根目錄驗證一次翻轉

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

兩個節點之間只有一條權重為 1 的邊。[SpinSystemEnvironment](src/environments/base.py) 只累加上三角中的正權重邊，再將自旋公式的結果除以 4，因此切開這條邊得到 0.5 分，獎勵為 0.25。再次選取同一節點會直接回傳 −1 並結束回合。

## 訓練範例與已知限制

```bash
python examples/run_eco.py
python examples/run_s2v.py
```

兩個 CPU 範例都從 10 張各有 20 個節點的 BA 圖中抽樣訓練 100 回合。[Trainer](src/utils/train.py) 將權重存入 `models/`，將訓練紀錄與曲線存入 `results/`。要縮短實驗，可調低 `train(..., num_episodes=100)` 的回合數。

**預設的評估流程無法跑完。** [DQNAgent](src/agents/dqn.py) 的輸入和輸出維度都取決於節點數。請先把測試圖的 50 改為 `config['num_train_nodes']` 才能載入權重。將評估結果寫入 JSON 前，還需要對 `solutions` 中的每個 NumPy 陣列呼叫 `.tolist()`。

執行 `python -m pytest -q tests/test_basic.py` 可查看例外。直接執行 [test_basic.py](tests/test_basic.py) 會攔截錯誤。預設設定中的 `RewardSignal.BLS` 是列舉值，直接建立環境時請傳入字串 `"BLS"`。

下方的快速指南和貢獻指南以簡體中文說明如何更換圖形、調整參數與驗證修改。

[run_eco.py](examples/run_eco.py) · [run_s2v.py](examples/run_s2v.py) · [config.py](config.py) · [QUICKSTART.md](QUICKSTART.md) · [CONTRIBUTING.md](CONTRIBUTING.md)
