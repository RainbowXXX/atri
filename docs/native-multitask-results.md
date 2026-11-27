# 原生续写格式与更充分覆盖

上一轮内部选择任务使用包装提示及 EOS，外部选择评测使用原始上下文且不加 EOS。新增 `--native-choice-format`，选择任务以原始上下文预测完整选项；短答案任务仍保留自己的答案格式。默认行为不变。

本轮固定从 `runs/answer-start/checkpoint.pt` 初始化两臂，seed 42、8,000 步、每任务 batch 4、FineWeb batch 4×128，lr 0.0001、回放权重 0.5、额外选择损失权重 0.5、score scale 5。候选对选择任务反传，对照只对相同 QA 与 FineWeb 回放反传。使用原有数据和全部选项长度过滤，PIQA 256、HellaSwag 160；上下文上限 256，高于训练数据实际最长 53/136，因此无训练上下文截断。

候选内部开发（PIQA 过滤后 255 条、HellaSwag 256 条）PIQA 61.18%、HellaSwag 25.39%；对照分别 53.33% 和 25.00%。候选 NQ、CommonsenseQA 开发答案 token loss 由 3.05/3.73 升至 3.27/3.87；SciQ loss 从 3.13 降至 1.97。

每任务曝光 32,000 次，FineWeb 4,096,000 个目标 token。候选与对照之间可检验选择任务监督作用；与上一轮比较同时改变格式、batch 和覆盖量，**不能单独归因于格式修正**。这是多个改变的组合干预，不是单变量格式消融。验证集已被多轮研究查看，不能称盲测。

```bash
uv run --no-sync python -m ai.multitask \
  --init runs/answer-start/checkpoint.pt --output runs/multitask-native-candidate \
  --steps 8000 --batch-per-task 4 --replay-batch-size 4 --seq-length 128 \
  --lr 0.0001 --replay-weight 0.5 --commonsense-weight 0.5 --choice-score-scale 5 \
  --piqa-context 256 --piqa-target 256 --hellaswag-context 256 --hellaswag-target 160 \
  --supervise-commonsense --native-choice-format --seed 42 --log-every 500 --save-every 1000
```

对照去掉 `--supervise-commonsense`，输出改为 `runs/multitask-native-control`。保留全部旧模型和规范核心。训练结束使用同一完整评测和审计：

```bash
uv run --no-sync python scripts/evaluate_multitask.py \
  --candidate runs/multitask-native-candidate/checkpoint.pt \
  --control runs/multitask-native-control/checkpoint.pt --output results/multitask-native
```

主要观察两个常识任务相对匹配对照是否改善、正确上下文相对空/错配是否有收益、自由回答及 FineWeb 是否受损。仅选择题提升不能达到正常常识目标。本轮不训练观察器，推理期学习仍用单独的会话评测；多输入和自主观察目标仍保留。

## 已完成结果

两臂各完成 8,000 步，候选约 587 秒，对照约 446 秒。两者前向与采样相同，反向计算不同，不声称等计算。初始化 13,976,832 参数。

| 验证指标 | 初始化 | 候选 | 对照 |
| --- | ---: | ---: | ---: |
| PIQA token 归一化（1,024） | 54.00% | 58.20% | 53.52% |
| PIQA 空上下文 | 52.73% | 55.08% | 53.81% |
| PIQA 错配上下文 | 53.12% | 54.10% | 53.42% |
| HellaSwag token 归一化（1,024） | 28.42% | 28.52% | 27.34% |
| NQ 闭卷 EM（3,610） | 3.88% | 4.79% | 5.04% |
| CommonsenseQA 闭卷 EM（1,221） | 2.70% | 1.80% | 1.88% |
| SciQ 闭卷 EM（1,000） | 0.20% | 1.00% | 1.10% |
| SciQ 有证据 EM（887） | 1.13% | 18.26% | 18.15% |
| FineWeb token loss | 4.20784 | 4.23606 | 4.17761 |
| TinyStories token loss | 2.78415 | 2.89794 | 2.79713 |

PIQA 候选相对对照胜/负 161/113，差 +4.69 个百分点，配对精确 p=0.00443；候选原问题相对空问题为 121/89（p=0.0322），相对错配为 131/89（p=0.00558）。这提供了使用上下文的局部信号，但未做多重检验校正且仅一个种子，验证集已多次查看，不能作为最终盲测结论。HellaSwag 相对对照 160/148，p=0.531；NQ 36/45，p=0.374。自由问答没有选择监督增益，旧 CommonsenseQA 及语言预测受损。不能从该实验单独区分格式对齐和更充分曝光的贡献。

独立采样审计覆盖每任务 32,000 次抽样；唯一训练样本 NQ 26,268/78,493、CommonsenseQA 8,540/8,763、SciQ 9,890/10,389、PIQA 12,054/13,200、HellaSwag 19,632/29,874。FineWeb 为 4,096,000 个目标 token。输入哈希、最终 CPU/CUDA RNG 和参数形状匹配；这不证明 FineWeb 已进行基准去污染。

结果目录 results/multitask-native：训练审计通过；30 份 NQ/CommonsenseQA 报告共 45,783 条回答按记录批次全量重载，480 条逐题抽查无差异；SciQ 三核心共 8,322 条回答按记录批次重载一致；PIQA 九份报告各 32 条保留原批次重算，HellaSwag 六份各 16 条重算；30 条固定生成和 6 项语言 loss 重载一致。分数只抽查子集，不声称全部选项复算，也不保证改变批次后输出一致。167 项 unittest 通过，额外验证原生格式的严格恢复与采样重建通过。

候选 FineWeb 会话适配 20×6 段，先评分后更新 loss 4.11509→4.10035，共享核心权重不变；这里只验证因果预测适配，不代表反馈纠错或自主观察已达标。

检查点 SHA256：候选 af8eba2351af681cc3ef56219b453805c614962aac547040d0fb136ca980b210；对照 abe3e416dbd9becd4bccca1c591b69dd32bd84a9076e9b432b5ad19b60d3b747。全部训练/评测进程正常结束，规范核心未替换。

第二种子和本地历史留出题复现见 [复现结果](native-replication-results.md)：token 归一化 PIQA 选择分数方向复现，但空/错配上下文也提高，不能确认模型使用了正确语境；HellaSwag 原始准确率与语言/故事保留均没有清晰提升。该结果不改变规范核心，正常常识、稳定推理期学习、多输入和自主观察的完整目标仍未达成。
