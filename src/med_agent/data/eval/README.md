# 30 条合成评测集

由 `scripts/build_eval_set.py` 生成：

- `dialogues/`：医患对话
- `gold/`：字段级 `EMRExtraction` gold（含 evidence quote 和轮次）
- `manifest.json`：case 清单，`hard=true` 为口语挑战变体
- `report_failure_cases.md`：运行评测后自动生成的失败案例

覆盖场景：高血压、稳定性冠心病、心房颤动、心力衰竭、血脂异常、PCI 术后。

第 5 个变体是口语挑战集：

- 同义症状：胸口发闷、喘不上气、腿肿、脑袋发晕
- 品牌药名：络活喜、倍他乐克、波立维、诺欣妥等
- 后缀否定：糖尿病也没有
- 家属称谓：老爷子 / 老太太
- 检查别名：心脏超声

运行：

```bash
uv run python scripts/run_extraction_eval.py --mode mock
uv run python scripts/run_extraction_eval.py --mode llm   # 需配置 DeepSeek
```

注意：mock 模式与模板共享词汇，分数是上限参考；真实临床性能必须用 LLM 模式和更大规模医生标注集验证。
