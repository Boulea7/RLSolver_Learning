# RLSolver Learning · MaxCut

[简体中文](README.md) · [繁體中文](README.zh-TW.md) · [English](README.en.md) · 日本語 · [Русский](README.ru.md)

[RLSolver](https://github.com/Open-Finance-Lab/RLSolver) をもとに、最大カット問題の解を組み立てる二つの方法を比較する学習用プロジェクトです。各頂点のスピン（±1）が所属するグループを表し、反転するとグループをまたぐ辺が変わります。どちらも同じ DQN を使います。表ではスコアの変化量を Δ、頂点数を n とし、既定の正規化を適用しています。

| 手法 | 初期状態と操作 | 有効な操作の報酬 |
| --- | --- | --- |
| [ECO](src/algorithms/eco.py) | ランダムに初期化し、同じ頂点を何度でも反転できる | `BLS` · max(Δ, 0) / n |
| [S2V](src/algorithms/s2v.py) | 全頂点を +1 で初期化し、反転は各頂点につき 1 回まで | `DENSE` · Δ / n |

## リポジトリのルートで反転の結果を確認する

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

二つの頂点を重み 1 の辺で結びます。[SpinSystemEnvironment](src/environments/base.py) は隣接行列の上三角にある正の重みの辺だけを集計し、スピンを使った式の値を 4 で割ります。この辺を切るとスコアは 0.5、報酬は 0.25 です。同じ頂点をもう一度選ぶと、報酬 −1 で直ちにエピソードが終了します。

## 学習例と既知の制約

```bash
python examples/run_eco.py
python examples/run_s2v.py
```

どちらの例も CPU を使い、頂点数 20 の BA グラフ 10 個から抽出して 100 エピソード学習します。[Trainer](src/utils/train.py) は重みを `models/` に、学習記録とグラフを `results/` に保存します。短時間で試すには `train(..., num_episodes=100)` の回数を減らします。

**既定のままでは評価が完了しません。** [DQNAgent](src/agents/dqn.py) の入出力次元は頂点数で決まります。重みを読み込めるように、テスト用グラフの頂点数 50 を `config['num_train_nodes']` に変更します。さらに、評価結果を JSON に書き出す前に `solutions` 内の各 NumPy 配列を `.tolist()` でリストに変換する必要があります。

例外を確認するには `python -m pytest -q tests/test_basic.py` を実行します。[test_basic.py](tests/test_basic.py) を直接実行すると例外が捕捉されます。既定値の `RewardSignal.BLS` は列挙型なので、環境を直接作る場合は文字列 `"BLS"` を渡してください。

グラフの変更、パラメータ調整、検証手順は以下のガイド 2 本に簡体字中国語でまとめています。

[run_eco.py](examples/run_eco.py) · [run_s2v.py](examples/run_s2v.py) · [config.py](config.py) · [QUICKSTART.md](QUICKSTART.md) · [CONTRIBUTING.md](CONTRIBUTING.md)
