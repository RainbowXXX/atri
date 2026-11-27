# 改写问题的在线学习与来源版本诊断

2026-10-18：新增默认关闭的 `ProvenanceScope`，尝试让已经学到的会话事实用于改写问题，并让这些问题受到来源版本检查。结果显示部分迁移，但相似度不能可靠判断两个问题是否具有相同答案；当前不启用为默认能力。

## 设置与结果

复用 [窗口反馈实验](window-feedback-results.md) 的四个八事实 SciQ test 会话和已保存适配器。代理编写了 [32 个改写与 8 个相邻问题](window-feedback-paraphrases.json)，后者在四个会话分别探测，共 32 次。改写未用于反馈或训练。原问题已接受显式 test 标签反馈，部分来源曾被合成修正，因此改写按各会话当前来源目标评分，而不是一律按原始科学答案评分。这不是独立泛化基准。

| 生成方式 | 改写正确数 / 32 |
| --- | ---: |
| 冻结语言核心 | 1 |
| 直接使用会话适配器，无来源门控 | 20 |
| 既有精确问题来源门控 | 1 |
| 可选语义来源门控 | 12 |

精确门控没有识别新措辞，会退回冻结核心；这掩盖了部分适配器迁移。语义门控沿用此前 QQP 查询器 seed 42 和开发集阈值 `0.6604902744293213`，没有对这些改写重新调阈值。32 个改写中有 14 个唯一匹配，均匹配到预期原问题，无歧义；其余没有获得适配器许可。匹配成功也不保证生成正确，因此最终为 12/32，低于无门控适配器的 20/32。

相邻非等价请求中，3/32 被错误许可使用适配器，三次都改变了输出。具体包括“有脊椎”匹配“无脊椎”、“中间厚的透镜”匹配“边缘厚的透镜”，以及“不同物种间竞争”匹配“同种竞争”。最后一例冻结核心原本正确回答 `interspecific competition`，误匹配后变为 `intensity`。相关余弦分别为 0.734、0.768、0.692；高相似不等于关系等价。

## 实现与版本修正

`src/ai/provenance_scope.py` 仅保存原问题向量，不保存答案。精确问题优先；唯一超阈值匹配可以启用适配器，多匹配返回 `ambiguous_provenance`。生成始终输入实际改写，未替换成原问题。推理时清空答案回放/审计存储，禁止读取正文，并检查权重不变。

`VersionedFactPipeline` 将解析到的原问题用于来源版本检查。识别到旧版本时返回 `needs_observation`；重新观察使用实际问题查询向量，旧来源身份可用于显式复核。更新只接受实际交付的原问题核验标注，不把改写当作新监督。若交付标注明确对应实际问题，该标注优先于近似匹配。保存/恢复校验范围配置及组件哈希；CLI 仅在同时指定 `--scope-query` 与 `--scope-calibration` 时启用。

另建四条 revision 3 分支，将来源恢复为最初真实证据。三个已识别改写均先拒绝过期回答，重新交付原问题反馈，各更新 20 步后答对；一个未识别改写没有更新，仍答错。这里只验证三条匹配路径的版本处理，不证明未知改写也能可靠纠错。

## 验证与复现

202 项测试通过。独立进程经生产组件工厂重载语义会话的 104 次生成，输出及匹配诊断一致，正文读取为零，共享和适配器参数不变；原问题输出也与旧报告一致。新 CLI 一会话运行及其 20 次重载通过；默认关闭时旧会话的 80 次重载保持一致。重载一致性不验证语义等价或答案真实性。

报告位于 `results/window-feedback-paraphrase-baseline.json`、`results/semantic-feedback-seed42.json`、`results/semantic-feedback-seed42-audit.json`。复现使用新的输出路径，依赖已有窗口反馈会话与查询检查点：

```bash
uv run --no-sync python scripts/probe_feedback_paraphrases.py \
  --output results/my-paraphrase-baseline.json
uv run --no-sync python scripts/probe_semantic_feedback.py \
  --output results/my-semantic-feedback.json \
  --sessions-output runs/my-semantic-feedback
uv run --no-sync python scripts/audit_semantic_feedback.py \
  results/my-semantic-feedback.json --output results/my-semantic-feedback-audit.json
```

FineWeb/FineWeb-Edu 继续提供语言预训练，见 [训练入口](fineweb-training.md)。本次没有新增 FineWeb 预训练或查询器训练。下一步应检验能区分相反关系的问题等价模型，并单独衡量误激活与旧知识损伤；不能通过提高这组诊断题成绩来宣称获得正常常识。可靠语义迁移、自主反馈、多输入和通用智能目标仍未完成。
