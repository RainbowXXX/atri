# FineWeb 文本预训练

中文 FineWeb 2 试验及其明确能力边界见 [中文语料与 pilot 结果](chinese-pretraining-results.md)。

新增 [扩充与文本重叠检查](fineweb-expansion-and-overlap.md)：旧缓存逐 token 核验通过，但发现 5 篇训练文档与固定评估文本有 13 词重叠。新分片 25 万篇采样、过滤、重扫及 2.718 亿训练 token 的全量缓存审计均已完成；历史核心不视为严格去污染模型。可选 [BF16 预训练](bf16-pretraining.md) 已通过小模型 CUDA 与恢复验证，大规模吞吐尚待探测。

后续 [容量预训练对照](capacity-pretraining-results.md) 完成 630 万/7,138 万参数各 6,553.6 万目标 token。语言预测改善未转化为可靠常识；完整评分重载通过，匹配问答已启动。

已完成 [更大循环核心的匹配预训练](capacity-pretraining-plan.md)：同一 FineWeb-Edu 缓存、相同 32,000 步与采样窗口，从头训练 630 万和 7,138 万参数核心。最终评分与独立重载已完成；检查点采用既有原子保存与固定 horizon 恢复。当前进度见 [匹配问答阶段](capacity-qa-progress.md)。

后续 [审核改写两种子续训](reviewed-rewrite-training-results.md) 使用本页核心及 FineWeb 回放，四臂各新增 204.8 万 FineWeb 目标 token。同事实第三问法有有限改善，常识仍弱；语言 loss 改善不能单独归因改写，显式反馈适配仍可用。

后续 [教师改写质量检查](question-rewrite-quality-results.md) 尝试改善下游问法迁移，但小教师提案存在错误监督风险。尚未进行增广训练；本页 FineWeb/FineWeb-Edu 训练路径可继续使用。

后续 [均衡覆盖第二种子与保持复核](qa-coverage-replication-results.md) 表明：同一 FineWeb-Edu 预训练初始化下，均衡覆盖的问答验证收益较不稳定，FineWeb/教育文本仍出现语言遗忘。显式反馈适配可用，但尚未解决语义迁移及统一观察学习。

新增 [下游问答的均衡覆盖](qa-balanced-coverage-results.md)：`ai.qa train --qa-sampling paired_epochs` 保证每轮每题/模式曝光。固定 FineWeb 回放下改善了 SciQ 原题和部分验证回答，但尚未获得正常常识或可靠改写迁移；不改变本页语言预训练采样。

后续 [长预训练的匹配问答迁移](qa-pretraining-transfer-results.md) 已完成：两臂相同 SciQ 与 FineWeb 回放，原题拟合略增但验证泛化未改善。实际采样暴露出部分事实/模式训练不足，不能把预训练或下游训练的累计 token 数当作每条事实的充分训练证据。

现支持固定 horizon 的学习率调度：`--schedule-steps 32000 --warmup-steps 500 --min-lr-ratio 0.1`，恢复时保持这些值。`--eval-every 2000 --log-every 1000` 可记录固定验证窗口趋势。新的 [扩大预训练实验](long-pretraining-results.md) 已使用上述配置完成 32,000 步，语言预测改善但无可靠常识收益；239 项测试和独立审计通过。

新增可选 `ai.subword train --chrono-max 256`，仅用于新核心的输入/遗忘门时间尺度初始化。FineWeb-Edu 的 [匹配训练与常识评估](chrono-initialization-results.md) 未显示可靠收益，默认关闭；非默认配置纳入严格恢复校验。

已补充 [奖励查询与内容学习共存实验](bandit-retention-results.md)：本页训练的语言核心可冻结后接入独立查询奖励更新和循环内容适配，但历史 PIQA 评分仍接近随机，尚无正常常识证据。

现有 FineWeb/FineWeb-Edu 语言核心已用于 [空间观察闭环](spatial-language-results.md)：冻结核心，通过投影接收标识预览与实际查询包并生成文本。合成任务通过不等于 FineWeb 已训练出常识或主动观察；空间查询另用显式监督训练。

最新提供 [循环输入适配](recurrent-adaptation-results.md)：可在本页预训练核心的基础上，通过显式会话反馈改变 LSTM 循环状态。该路径与 FineWeb 预训练分阶段运行；本次匹配实验没有获得改写泛化收益。

文本观察器现可用 `--cache-capacity`、`--coarse-tokens` 和 `--precision-weight` 训练实际有限缓存和离散精度路径，详见 [有限缓存训练结果](bounded-fineweb-results.md)。该路径要求冻结语言核心，独立评估自动恢复检查点中的缓存设置。

2026-10-18 已用现有 BPE 语料完成第二个种子的观察器训练及独立重载，具体命令和结果见 [FineWeb 观察器验证](fineweb-observer-replication.md)。统一的合成观察/遗忘原型另见 [原型结果](adaptive-agent-results.md)，尚未与文本预训练合并。

## 数据来源与本机验证

使用官方 [HuggingFaceFW/fineweb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) 的英文网页文本，配置 `sample-10BT`，固定版本 `9bb295ddab0e05d785b879661af7260fed5140fc`。官方元数据声明数据库许可为 ODC-BY；使用或发布数据时保留来源及对应许可说明，网页内容自身的权利不因数据库许可而消失。

本机 Hugging Face 主站超时，`hf-mirror.com` 可访问。2026-10-07 已通过镜像对首个 Parquet 分片流式读取 100 篇网页，保存约 266KB 文本：92 篇训练、8 篇验证。完整分片约 2GB，流式读取仅访问需要的行组与元数据，不承诺网络传输量等于保存的文本量。初始样本取分片前部，并非全库均匀采样。

RTX 5070 上使用 297,472 参数的残差序列 LSTM、宽度 128、2 层、batch 8、序列 128、100 步，验证损失从 5.584 降到 2.438。数据位于 `data/fineweb-small/`，检查点和指标位于 `runs/fineweb-small/`。这些大文件目录已加入 `.gitignore`。这是管道验证，8 篇验证文档不足以评估广泛的语言能力。

## 复现命令

当前环境已经安装 `datasets`，并刷新项目入口。新环境可用 `uv sync --extra fineweb`；已有 CUDA PyTorch 环境可用以下命令安装额外依赖，避免重新同步 torch wheel：

```bash
uv pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple datasets
uv pip install --no-deps -e .
```

可连接官方主站时：

```bash
uv run --no-sync ai-fineweb prepare --documents 200 --output data/fineweb-new
```

本机可用的镜像路径：

```bash
uv run --no-sync ai-fineweb prepare \
  --data-file 'https://hf-mirror.com/datasets/HuggingFaceFW/fineweb/resolve/9bb295ddab0e05d785b879661af7260fed5140fc/sample/10BT/000_00000.parquet' \
  --documents 100 --max-bytes 1000000 --output data/fineweb-new
uv run --no-sync ai-fineweb train \
  --data data/fineweb-new --output runs/fineweb-new --steps 100 --device cuda
```

`--data-file` 也接受本地 Parquet 文件。已有数据或检查点目录不会被覆盖，复跑需选新的输出目录。`metadata.json` 记录下载路径、版本、采样限制和划分方式；指定本地文件时其中版本仅是命令声明，调用者需确认文件真实来源。

## 模型与评估边界

模型使用 UTF-8 字节词表：256 种字节加文档结束符，RMSNorm、逐层 LSTM 残差连接、共享输入输出 embedding。下一字节交叉熵训练，不依赖额外分词器。每个训练窗口单独初始化循环状态，不跨文档；该预训练入口不训练观察器、学习驱逐或在线参数更新。现已提供周期检查点及断点续训，并支持通过 `ai.generate` 检查语言核心的增量生成。

数据先按完整文档内容哈希去重、划分，再分别采样窗口，训练/验证内容交集会被拒绝。长文档在准备时截断，短于窗口的文档不参与该次训练。按文档均匀选取再随机选窗口，不等同于按字节均匀采样。评估每次固定采样同一组验证窗口；`bits_per_byte` 为损失除以 ln(2)，包含少量 EOS 预测，不应与 BPE 模型 perplexity 直接比较。

训练窗口在内存中加载，默认单个 split 最多 20MB 文本，可显式提高 `--max-data-bytes`。这条路径不用于直接训练整个 FineWeb。窗口采样器预先缓存满足长度的文档，避免每步扫描全数据。

`--save-every` 控制原子写入 `latest.pt` 的间隔；训练正常结束另存 `checkpoint.pt`。`--resume` 恢复权重、优化器与采样/RNG 状态，`--steps` 是总目标步数。数据文件哈希、宽度、层数、batch、序列长度、随机种子和学习率必须与原运行一致。续训使用新的输出目录，避免覆盖已完成结果。相同 CPU 配置的分段与连续训练在测试中权重和优化器状态完全相同；不保证跨硬件/PyTorch 版本位级一致。早期检查点没有数据哈希，严格续训会拒绝它们。

显式 Parquet 路径现采用 `pyarrow`/`fsspec` 按小批次读 `text/id/url` 列并显式关闭生成器，禁用行组预取和 Arrow 读取线程。20K 数据准备曾在写完后不能及时退出；已核对完整输出后停止旧准备进程。新版在真实远程 100 文档样本上正常退出，文本及划分与原流程一致；仍未重新读取全部 20K 来验证退出行为。

更大的语言训练及其负面常识结果见 [扩大训练实验](language-scaling-results.md)。现已支持训练集拟合 BPE、文档预分词缓存及子词观察器，命令和结果见 [子词与集成实验](subword-results.md)。

## 教育文本与冻结词表续训

`prepare --dataset HuggingFaceFW/fineweb-edu` 可接入教育筛选版本。显式 Parquet 路径仍覆盖 Hub 解析，因此需要同时设置正确的数据集名、固定 revision 和 URL，避免元数据误标。`--exclude-data` 可重复传入已准备目录，排除其中 train/validation 的相同截断文本；这是精确哈希去重，不是语义或子串去污染。

`ai.subword prepare --tokenizer` 复用已有词表并逐字节保留 tokenizer JSON，不重新拟合新数据。`ai.subword train --init` 开始新的预训练阶段，要求词表及核心宽度/层数一致，保留已有注意力配置，重建优化器并记录初始检查点哈希；`--resume` 用于该阶段内部续训。两个参数可一起使用，续训时必须保持原 `--init` 和数据文件。`ai.subword evaluate` 独立重载核心，以固定窗口报告语言 loss 和文件哈希。

```bash
uv run --no-sync ai-fineweb prepare \
  --dataset HuggingFaceFW/fineweb-edu \
  --revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9 \
  --data-file https://hf-mirror.com/datasets/HuggingFaceFW/fineweb-edu/resolve/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/000_00000.parquet \
  --documents 50000 --max-scan 100000 --max-bytes 256000000 \
  --exclude-data data/fineweb-20k --output data/edu-new
uv run --no-sync python -m ai.subword prepare \
  --data data/edu-new --output data/edu-bpe-new \
  --tokenizer data/fineweb-bpe/tokenizer.json --max-input-bytes 256000000
uv run --no-sync python -m ai.subword train \
  --data data/edu-bpe-new --init runs/subword-4k/checkpoint.pt \
  --output runs/edu-new --steps 8000 --lr 0.0005
uv run --no-sync python -m ai.subword evaluate \
  runs/edu-new/checkpoint.pt --data data/edu-bpe-new --output results/edu-new-loss.json
```

该命令仍是有界内存中的文档采样实验，不是整个 FineWeb-Edu 的大规模训练；词元缓存文件过大时，独立评估需要显式提高 `--max-data-bytes`。训练默认 384 宽、4 层，初始化其他尺寸时必须指定匹配值。FineWeb-Edu 数据库同样声明 ODC-BY；保留来源及原网页权利说明。

## 如何用于观察和遗忘

FineWeb 提供语言与事实分布，可以先训练文本编码/生成核心。它没有“观察/驱逐”动作标签，标准自回归 loss 不会自动训练观察器和驱逐控制器。当前已有 [自然问题词元查询器](token-observer-results.md)、[真实文本缓存与学习驱逐](text-cache-results.md) 以及 [显式反馈的会话事实适配](online-fact-learning-results.md)，并已通过 [版本化来源反馈路径](versioned-feedback-results.md) 接通观察、缓存失效和推理期参数纠错；组件仍分别训练，反馈依赖明确的外部核验，尚无统一自主学习目标。接下来可把同一篇文档的过去段落作为可检索事件日志，为只依赖过去证据可回答的问题生成必要证据 ID，在有限缓存与读取预算下联合训练。需要另外验证语义改写查询和纠错，分别报告语言预测和记忆行为指标，确保所有检索结果的时间早于当前预测位置。

新增 [问题向量选择窗口实验](window-observation-results.md) 给出了可运行的两阶段路径：先用 FineWeb/FineWeb-Edu 的下一词元目标训练冻结语言核心，再用 SciQ 的真实问题与答案跨度训练轻量 LSTM 区域查询器；SciQ 只教观察任务，不被描述为 FineWeb 标签。区域位置在固定 64-token 预算下改善证据读取，但此次监督训练相对区域训练前查询器的增益很小，学习精度策略没有改善 validation。该路径用于检验“预训练语言核心 + 下游观察监督”，不能说明 FineWeb 自监督本身已学会观察或遗忘。
