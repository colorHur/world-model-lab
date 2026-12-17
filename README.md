# World Model Lab · 世界模型的可靠视界

**同一个 Pendulum 模型，为什么能得到 43 步和 65 步两个答案？**
从真实观测出发，让模型沿给定动作序列连续预测。只看第 h 步，预测误差在约 43 步越过阈值。把前 h 步放在一起统计，早期的小误差会把交点推迟到约 65 步。

[下载离线交互演示](https://raw.githubusercontent.com/colorHur/world-model-lab/main/demo.html) · [评测核心](wmlab/horizon.py) · [实验记录](docs/EXPERIMENTS.md) · [复现说明](docs/REPRODUCE.md)

将 [demo.html](demo.html) 保存到本地，用浏览器打开。切换开环和闭环，拖动阈值，再试着把无人机的发送周期从 24 步调到 48 步。所有曲线来自已保存的 CPU 仿真实验。

![交互演示预览，开环逐点和累积口径分别在 42.99 和 64.83 步越阈](assets/demo.png)

## 如何测量

PyTorch 编码器把状态映射到 32 维潜空间，转移模型结合动作预测下一潜状态，解码器还原观测。**开环**沿潜状态递推，**观测闭环**每步把预测观测重新编码。两者使用记录的动作序列。无人机任务另有控制器根据估计状态选择动作。

定义逐点误差 `NMSE(h) = MSE(预测观测 h, 真实观测 h) / Var(真实观测 h)`。在递增的评测网格上，取首次严格超过阈值的位置，与前一点线性插值得到 **H\***。首点已超阈时返回首点，全程未超阈时返回 `None`。稀疏网格可能漏掉短暂越阈，实验 07 另有逐步采样对照。

| Pendulum-v1 · seed 0 · 阈值 0.05 | 潜空间开环 | 观测闭环 |
|---|---:|---:|
| 验证集，逐点 MSE / 当步目标方差 | **42.99** | **39.01** |
| 验证集，前缀 MSE / 前缀目标方差 | 64.83 | 51.96 |
| 独立长轨迹，逐点 MSE / 全局目标方差 | 25.71 | 25.57 |

- **口径影响**。前两行来自相同验证轨迹，累积口径分别高出 **50.8% 和 33.2%**。第三行同时更换了轨迹和分母，无法单独归因于其中一项。
- **重复性**。实验 02 使用 30 条验证轨迹，实验 04 使用 20 条独立的 1000 步轨迹。开环和闭环分别抽取 512、256 个窗口，最大视界 190 步。实验 07 单独使用 4096 个窗口，5 个种子的开环逐点 H* 为 **26.93 ± 11.41 步**（均值 ± 样本标准差，稀疏网格）。
- **跨环境验证**。在 CartPole 上沿用同一评测流程，检查短轨迹下能否观察到越阈。不同环境的步数受动力学与采样方式影响，适合在各自环境内比较。

## 从预测误差到控制决策

在 [UAV 闭环跟踪实验](scripts/16_task_horizon.py) 中，将发送周期从 24 步提高到 48 步，实际发送率从 **4.00% 降至 1.92%**，平均跟踪距离从 **3.84 增至 6.28**，逃逸率从 **0% 升至 33%**。选发送周期时，需要给出任务能承受的跟踪偏差和逃逸风险。

另外两组实验检验比较方法本身。

- [固定预算改变发送时机](assets/31_x44_timing.png)时，估计误差与跟踪距离的变化幅度差异很大。选择调度策略时直接评估任务指标。
- [想象训练的对照实验](assets/35_reference_learner_audit.png)中，真实环境 PPO 在 3 个种子上都没超过随机基线。因此这组实验无法判断想象训练的收益。后续通过单因素消融定位到训练超参数。

## 复现

**只复算指标**需要 Python 3.10+，无需训练依赖。脚本从[曲线快照](assets/rollouts.json)计算两种反馈方式、20 档阈值对应的交点，并重新生成演示页。

```bash
python scripts/build_demo.py
python -m unittest discover -s tests -p test_horizon.py
```

**重新训练**请在干净的 Python 环境中安装依赖。前两条实验命令完成 Pendulum 训练和分析，其余命令分别生成独立评测、种子统计和无人机结果。

```bash
python -m pip install -r requirements.txt
python scripts/02_train_world_model.py --config configs/pendulum.yaml --tag 02_world_model_pendulum
python scripts/03_analyze_horizon_curve.py outputs/02_world_model_pendulum.json
python scripts/04_channel_tracking.py --config configs/channel.yaml
python scripts/07_seeds_threshold.py
python scripts/16_task_horizon.py
python scripts/build_demo.py --outputs outputs --out outputs/demo.html
python tests/test_channel_and_aoi.py
```

[CartPole 配置](configs/default.yaml) · [Rollout 实现](wmlab/rollout/imagine.py) · [实验索引与历史结果](docs/README-FULL-2026-10-27.md) · [完整研究记录](docs/)

研究范围为低维动力学和简化无人机仿真。演示页展示归档曲线的复算结果，重新训练得到的交点可能随环境和采样波动。
