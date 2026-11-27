# 教师表示蒸馏试验

## 当前结论

已实现可选的训练期表示蒸馏，并实际完成同起点、同数据采样的 500 步蒸馏和对照训练。学生仍是 689 万参数的残差 LSTM/有界注意力核心，推理不需要教师。科学问答验证指标略升，但本轮不足以确认稳定收益；基础事实问题仍全部错误，常识目标未达成。

本轮保留 `runs/qa-attention/` 和此前已验证的观察/指针检查点。蒸馏核心没有重新训练观察索引或指针，不能将旧观察器训练结果视为新核心的结果。学习遗忘仍是独立实验，尚未整合成完整智能系统。

## 教师与数据

教师为 `Qwen/Qwen2.5-0.5B-Instruct`，原生 Transformers 加载，`trust_remote_code=False`，只读取本地文件；模型许可 Apache-2.0。固定 revision 为 `7ae557604adf67be50417f59c2c2f167def9a775`，权重 SHA-256 为 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`。代码同时核验固定权重哈希及下载元数据，记录 tokenizer/config 哈希。

教师诊断使用 SciQ validation 的前 64 题：闭卷 EM 15.63%、F1 20.68%；有证据的 57 题 EM 57.89%、F1 72.78%。首都/冰点/口渴问题分别回答 Paris/0/Water，浮冰回答不够精确。教师预训练是否见过基准未知，不能当作无污染基线，也不能把生成答案直接认定为可靠标签。详细记录在 `results/teacher-qwen05-qa.json`。

缓存只读取 10,389 条 SciQ **train**，每题分别编码闭卷和有证据前缀，共 20,778 个向量。教师看到的是学生 BPE 截断后再解码的同一问题/证据，证据上限 256 token、问题上限 96 token；不传入正确答案或干扰选项。validation/development/test 不写入蒸馏缓存；训练用人工正确答案做原有 CE，validation 仅评估，官方 test 未评测。

SciQ 仍适用 CC BY-NC 3.0，教师许可不改变数据许可。FineWeb 仍使用已有 20K 网页、4096 BPE 缓存，没有新增网页或进行完整基准去污染。本次后续实验设计已参考之前的 validation 结果，属于探索性研究。

缓存为 `data/sciq-teacher-features/features.pt`，SHA-256 为 `756512de41dade009b1dd97111d1be1bfb2fe5b522c98ae1ffa429dbf7f6fe82`。包含原始 float16 表示、训练集分模式均值/标准差、行 ID 和前缀文本哈希。加载时验证文件哈希、train/tokenizer 哈希、行顺序、输入上限、两个模式的前缀顺序和张量形状/有限性。

## 损失与保存

从教师最后一个输入位置取最后层表示。学生从**第一答案 token 的预测位置**取隐藏表示，即只读完问题前缀的状态；任何后续答案 token 不影响该状态。目标按 train-only 分模式均值/标准差标准化后归一化，减少固定 assistant 模板共有分量。

```text
loss = answer_CE + 0.5 * FineWeb_next_token_CE
     + distillation_weight * (1 - cosine(project(student_prefix), teacher_target))
```

使用独立训练投影 `Linear(student_width, teacher_width)`，不放进语言核心 `state_dict`，另存投影及优化器；生成加载器只加载核心。默认关闭蒸馏，保留旧接口/检查点兼容。投影初始化隔离 Torch RNG，核心、QA、FineWeb 采样轨迹不受初始化影响。

严格续训校验缓存哈希和蒸馏权重，恢复核心/投影两个优化器及全部已有采样/RNG 状态。CPU 连续 4 步与 2+2 步续训的核心和投影完全一致；真实 GPU 从 500 步续训到 501 步也已跑通，目录 `runs/qa-distill-resume-smoke/`，不作为能力结果。

## 受控结果

两组均从 `runs/qa-attention/checkpoint.pt` 开始，新增 500 步，seed=42；batch 8、回放 batch 4×256、学习率 0.0002、闭卷/有证据约各半。蒸馏权重为 0.5，其余配置相同。最终 QA/FineWeb 采样 RNG、Torch CPU/CUDA RNG 均一致，第一步答案和回放损失相同。没有多种子或权重搜索。

| 模型 | 闭卷 EM / 1000 | 正确证据 EM / 887 | 打乱证据 EM / 887 | 固定 FineWeb loss |
| --- | ---: | ---: | ---: | ---: |
| 起点注意力模型 | 5.30% | 8.34% | 4.17% | 4.3616 |
| 再训练 500 步对照 | 5.90% | 8.12% | 4.51% | 4.3607 |
| 表示蒸馏 500 步 | 6.40% | 8.91% | 4.96% | 4.3605 |

对照相同题目，蒸馏闭卷修正 8 题、变错 3 题，双侧配对精确二项检验 p=0.2266；有证据修正 9 题、变错 2 题，p=0.0654。绝对能力仍低，差异不支持宣布稳定改进。开发集答案 loss 起点 2.5777，对照 2.6831、蒸馏 2.6722，均变差。蒸馏训练 loss 从 0.9937 降到 0.6502，不代表泛化成功。

迁移评估各 1024 题：PIQA 两组总似然/词元归一化准确率都为 52.93%/53.03%；HellaSwag 对照为 24.61%/25.78%，蒸馏为 24.51%/25.49%，没有观察到跨任务提升。蒸馏自由回答法国首都为 “the United States”、冰点为 “rising air column”、口渴为 “inhibiting acetylcholinesterase”、浮冰为 “it is dark”。这直接说明基础常识没有解决。

结果在 `results/qa-distill-{pilot,control}.json`、`results/piqa-qa-distill-{pilot,control}.json`、`results/hellaswag-qa-distill-{pilot,control}.json` 和 `results/generation-qa-distill-pilot.json`。这些是学生独立推理结果，没有外部教师参与推理。

随后独立重载蒸馏核心，在相同 FineWeb 验证条件上补测 50 文档会话在线适配：预测 loss 4.4187 -> 4.3884，共享核心所有权重不变。更新仅用已消费 token，排除尚未消费的下一块边界标签；每文档重置适配器。结果为 `results/online-qa-distill-pilot.json`。这说明原有适配接口仍可用，不证明稳定事实纠错或终身学习。

## 复现入口

当前 CUDA 环境继续用 `uv run --no-sync`；教师工具需要安装项目的 `teacher` extra。数据准备参见 [FineWeb](fineweb-training.md) 和 [SciQ](qa-training-results.md)。输出目录必须为空。

```bash
# 下载固定的原生教师快照；网络镜像仅作为下载来源。
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 uv run --no-sync python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision="7ae557604adf67be50417f59c2c2f167def9a775", local_dir="data/teachers/qwen05", allow_patterns=["config.json", "generation_config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "LICENSE", "README.md"], max_workers=2)'
uv run --no-sync python -m ai.teacher evaluate --output results/teacher-new.json
uv run --no-sync python -m ai.teacher cache --output data/sciq-teacher-new
uv run --no-sync python -m ai.qa train \
  --init runs/qa-attention/checkpoint.pt --steps 500 --output runs/distill-new \
  --teacher-features data/sciq-teacher-new --distillation-weight 0.5
uv run --no-sync python -m ai.qa train \
  --init runs/qa-attention/checkpoint.pt --steps 500 --output runs/control-new
uv run --no-sync python -m ai.qa evaluate runs/distill-new/checkpoint.pt \
  --examples 1000 --replay-data data/fineweb-bpe --output results/distill-new.json
uv run --no-sync python -m unittest discover -s tests
```

44 项测试通过，新增验证答案之后的 token 不影响蒸馏上下文、缓存完整性和模式对齐、带投影严格续训及独立学生加载。小规模单种子表示对齐没有解决广泛知识获取；后续仍需更丰富的语言/教育数据和可迁移语义训练，不能据此证明所有 LSTM 架构不可行。
