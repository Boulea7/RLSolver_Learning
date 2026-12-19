# 参与 RLSolver Learning

从 [两节点例子](README.md) 开始。提交问题时附上 Python 和 PyTorch 版本、设备、图类型、节点数、种子、复现命令及异常位置。

## 修改入口

- 修改动作与奖励时，检查 [自旋环境](src/environments/base.py) 的 `reset`、`step` 和 [最大割环境](src/environments/maxcut.py) 的 `get_solution`。测试覆盖反复翻转、非法动作终止、最佳解保存和分数尺度。
- 修改 [ECO](src/algorithms/eco.py) 或 [S2V](src/algorithms/s2v.py) 时，沿着 `create_environment` 和 `create_agent` 追踪配置。实际训练与评估共用 [Trainer](src/utils/train.py) 的 `_run_single_episode`。
- 新增问题可参考 `BaseEnvironment`。检查训练器依赖的割集字段，明确新问题如何返回解。新增算法可参照已有算法的两个工厂函数与训练、评估入口。

## 本地检查

从仓库根目录运行，无需单独构建。图工具测试会向当前目录写入测试文件，先确认同名文件可以覆盖。

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests/test_basic.py
```

[基础测试](tests/test_basic.py) 主要打印结果。对修改的行为补充明确断言，区分已有的奖励枚举错误和新增失败。涉及训练时复查[短训练](QUICKSTART.md)的两列分数。涉及评估时用相同节点数加载检查点，再读回完整 JSON，核对每张图都有对应的解。

PR 中说明行为变化、测试命令、实际结果及未跑项目。涉及分数或奖励时，附一张小图的手算结果，标明是否启用了归一化。文档改动请同步五种语言的入口与限制，避免夹带权重、结果文件或 Python 缓存。
