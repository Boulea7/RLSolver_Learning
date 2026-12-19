# RLSolver Learning · MaxCut

[简体中文](README.md) · [繁體中文](README.zh-TW.md) · [English](README.en.md) · [日本語](README.ja.md) · Русский

Учебный проект на основе [RLSolver](https://github.com/Open-Finance-Lab/RLSolver) позволяет сравнить два подхода к поиску максимального разреза. Спин (±1) задаёт группу вершины. При смене знака меняется набор рёбер между группами. В обоих вариантах используется одна и та же архитектура DQN. В таблице Δ обозначает изменение оценки за шаг, n — число вершин. Нормировка включена по умолчанию.

| Метод | Начальное состояние и ходы | Награда за допустимый ход |
| --- | --- | --- |
| [ECO](src/algorithms/eco.py) | Случайные спины, знак можно менять многократно | `BLS` · max(Δ, 0) / n |
| [S2V](src/algorithms/s2v.py) | Все спины равны +1, знак каждого можно сменить один раз | `DENSE` · Δ / n |

## Проверка одного хода из корня репозитория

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

Две вершины соединены ребром веса 1. Класс [SpinSystemEnvironment](src/environments/base.py) учитывает только положительные веса в верхнем треугольнике матрицы и делит сумму выражений со спинами на 4. Поэтому разрез этого ребра даёт оценку 0,5 и награду 0,25. Повторный выбор той же вершины сразу завершает эпизод с наградой −1.

## Примеры обучения и известные ограничения

```bash
python examples/run_eco.py
python examples/run_s2v.py
```

В обоих примерах обучение идёт на CPU и длится 100 эпизодов. Для каждого эпизода выбирается один из десяти BA-графов по 20 вершин. Класс [Trainer](src/utils/train.py) сохраняет веса в `models/`, а историю обучения и графики в `results/`. Для короткого запуска уменьшите число эпизодов в `train(..., num_episodes=100)`.

**С настройками по умолчанию оценка модели прерывается.** Размерности входа и выхода [DQNAgent](src/agents/dqn.py) зависят от числа вершин. Чтобы загрузить веса, замените 50 в генераторе тестовых графов на `config['num_train_nodes']`. Перед записью результатов в JSON также нужно преобразовать каждый массив NumPy из `solutions` в список с помощью `.tolist()`.

Запустите `python -m pytest -q tests/test_basic.py`, чтобы увидеть исключения. При прямом запуске [test_basic.py](tests/test_basic.py) перехватывает ошибки. По умолчанию задан элемент перечисления `RewardSignal.BLS`. При создании среды напрямую передайте строку `"BLS"`.

В двух руководствах ниже описаны выбор графов, настройка параметров и проверки. Оба текста на упрощённом китайском языке.

[run_eco.py](examples/run_eco.py) · [run_s2v.py](examples/run_s2v.py) · [config.py](config.py) · [QUICKSTART.md](QUICKSTART.md) · [CONTRIBUTING.md](CONTRIBUTING.md)
