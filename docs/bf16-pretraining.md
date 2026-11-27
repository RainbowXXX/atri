# 可选 BF16 LSTM 预训练

2026-10-18：为后续扩大 FineWeb 训练增加 `ai.subword train --precision bf16`，默认仍为 FP32。当前容量预训练/问答实验没有切换精度，也没有重新启动。

## 实际发现与修正

本机 PyTorch `2.14.1+cu132`、cuDNN 92400、RTX 5070 上，直接在 `torch.autocast('cuda', dtype=torch.bfloat16)` 内调用 `nn.LSTM`，实际输出为 FP16。最初的 dtype 测试失败，不能把开启 autocast 当作真正使用 BF16 的证明。

`LSTMLanguageModel.hidden_advance` 现仅在 CUDA BF16 autocast 下显式建立可微的 BF16 循环参数视图，禁用该次 LSTM 的自动转换，再使用 functional call；输出及 h/c 为 BF16，梯度仍回到原 FP32 主权重。默认 FP32 路径保持原调用方式。核心验证在 autocast 之外使用 FP32。

预训练检查原生 CUDA BF16 支持；BF16 模式写入严格恢复的数据/配置身份，拒绝从 BF16 检查点悄悄改成 FP32。旧 FP32 检查点的默认身份保持兼容。训练同时检查 loss 与裁剪前梯度范数的有限性。

## 已通过的范围

[实际验证记录](../results/bf16-pretraining-verification.json) 绑定代码和测试日志哈希。255 项测试通过，包括真实 GPU 上宽 16、两层小核心的：

- LSTM 前向实际 dtype 为 BF16，验证时为 FP32。
- 主权重、Adam 一阶/二阶状态为 FP32，状态有限。
- 连续四步与两步后保存、恢复再两步的最终权重逐位一致。
- 恢复时改变精度被拒绝。
- BF16 h/c 跨片段延续，梯度穿过冻结核心回到输入偏移，共享权重没有梯度。

这不是 7,138 万参数的吞吐或长期稳定性验证，也不保证跨硬件/版本确定性。临时参数转换及 cuDNN 权重整理有开销，必须等当前固定训练和评分释放 GPU 后，实际探测目标 batch/序列长度，才选择后续大训练配置；目前不声称速度提升。

```bash
# 仅示例；先完成新缓存审计及目标规模资源探测。
uv run --no-sync python -m ai.subword train \
  --data data/fineweb-edu-next250k-bpe --output runs/new-bf16-experiment \
  --width 1024 --layers 8 --precision bf16 --device cuda
```

新数据准备与污染检查见 [扩充记录](fineweb-expansion-and-overlap.md)。语言预测、常识、显式反馈迁移和查询观察仍需分别评估，不能用混合精度测试代替能力结论。
