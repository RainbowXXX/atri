# 统一观察、缓存与在线适配原型

`src/ai/adaptive_agent.py` 已把查询向量、粗/细观察、有限缓存、LSTM 推理和回答后反馈适配接到同一循环。当前任务是合成分类；FineWeb 的文本训练使用另一个语言核心，见 [FineWeb 训练说明](fineweb-training.md)。两者尚未共享端到端文本训练目标。

## 实现与信息边界

`EventLog` 保存版本递增的事件；发布后复制张量，缓存驱逐不删除来源。`WorkingMemory` 只保留固定数量的已观察表示、来源版本、精度和访问统计。查询网络根据键、问题精度模式和上一 LSTM 状态生成向量，用 top-k 选择来源；精度网络选择 coarse 或 fine 编码器。LSTM 据此输出答案，writer 选择驱逐槽或放弃写入。来源修正会使缓存失效。

训练包含答案、检索、精度和未来访问位置产生的驱逐监督。未来请求仅用于 writer 的训练标签，推理不调用 oracle。会话 `SessionAdapter` 在每题答案计分后才接收标签，更新不改变共享模型。

当前查询仍是有限整数键及显式粗/细模式，payload 是类别 one-hot；并非自然语言理解。`ModalityEncoder` 是扩展接口，当前只有向量编码器，未训练图像或音频输入。来源选择和版本检查仍遍历、复制日志 payload；`external_reads` 统计的是选中来源的编码器调用，不能解释成全部物理 IO 或总计算量。

## 已保存实验

seed 42、43、44 各训练 800 个 episode。seed 43/44 的原报告仅评估 1 个 episode，不能作为完整多种子效果复现。以下采用 seed 42 检查点、独立采样种子 31415、500 个 episode，每个 24 次查询，8 个来源、2 个缓存槽：

| 缓存策略 | 答案准确率 | 来源编码调用/episode | 缓存命中/episode |
| --- | --- | --- | --- |
| 学习驱逐 | 100% | 41.280 | 4.014 |
| LRU | 100% | 40.300 | 4.772 |
| FIFO | 100% | 40.656 | 4.690 |
| 无缓存 | 100% | 48.000 | 0 |

精度选择准确率均为 100%，版本修正能触发缓存失效。学习驱逐没有超过 LRU。当前允许每题重新读取来源，无缓存同样达到满分；任务缺少足够严格的读取预算，不能据此证明必要的长期记忆或学习遗忘能力。

另用人工类别重映射模拟反馈学习：冻结组为 0%，在线适配为 33.92%；前半段 35.78%，后半段 32.05%，没有持续上升。共享模型权重保持不变。这只证明会话适配能改变后续预测，尚不证明稳定吸收知识。

原报告位于 `results/adaptive-agent-seed42-holdout-rerun/metrics.json`。当前代码的重载复核位于 `results/adaptive-agent-current-audit/metrics.json`。测试覆盖未选中内容不影响输出、精度路径隔离、版本失效、反馈计分时序、重载后完整轨迹一致和驱逐后重新读取。

## 复现

```bash
uv run --no-sync python -m ai.adaptive_agent \
  --output runs/adaptive-new --steps 800 --episodes 200 --seed 42 --device cuda
uv run --no-sync python -m ai.adaptive_agent \
  --evaluate-checkpoint runs/adaptive-new/checkpoint.pt \
  --output results/adaptive-new-holdout --episodes 500 --seed 31415 --device cuda
uv run --no-sync python -m unittest discover -s tests -p test_adaptive_agent.py
```

下一步需要把过去的文本片段接到统一事件接口，严格禁止未来段落进入检索；同时增加未见实体、来源冲突及读取预算，再和同容量 LRU/FIFO 做配对比较。FineWeb 自回归训练提供语言学习信号，无法直接提供来源纠错、精度成本或理想驱逐标签，仍需单独构造这些任务。
