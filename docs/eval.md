# 评估集与指标

## 数据

- 30 条合成心血管对话，覆盖高血压、稳定性冠心病、心房颤动、心力衰竭、血脂异常、PCI 术后 6 个场景。
- 每个场景 5 个变体：人口学、血压/心率、吸烟、过敏状态不同。
- 第 5 个变体是**口语挑战集**：同义症状（胸口发闷、喘不上气、腿肿）、品牌药名（络活喜、倍他乐克）、后缀否定（“糖尿病也没有”）、家属称谓（“老爷子”）、检查别名（“心脏超声”）。
- 每条对话有完整 `EMRExtraction` gold，包含 evidence quote 和轮次；gold 记录能通过规则校验（30/30）。
- 文件：
  - `src/med_agent/data/eval/dialogues/*.txt`
  - `src/med_agent/data/eval/gold/*.json`
  - `src/med_agent/data/eval/manifest.json`
  - `src/med_agent/data/eval/report_failure_cases.md`（自动生成）

## 字段级指标

`scripts/run_extraction_eval.py` 把抽取结果拍平成原子事实：

- `symptom:头晕`
- `condition_pos:高血压` / `condition_neg:糖尿病`
- `med:阿司匹林`、`med_dose:阿司匹林:100mg`、`med_freq:...:qd`
- `allergy:青霉素`
- `family:父亲:冠心病`
- `vital:血压:156/94`
- `aux:心电图`
- `smoking:yes/no`、`age`、`sex`、`cc_duration`

计算 micro Precision / Recall / F1，并输出分类指标和失败案例。

## 当前 mock 基线

```text
overall: P=0.990 R=1.000 F1=0.995
template 子集: P=1.000 R=1.000 F1=1.000
hard 子集:     P=0.948 R=0.779 F1=0.855
clean 记录误报: 0/30
伪造药物拦截: 30/30
错误剂量拦截: 30/30
伪造过敏拦截: 30/30
```

**重要说明**：mock 抽取器与模板对话共享词汇，模板子集的 1.0 是上限参考，不代表真实临床性能。要得到真实抽取指标，配置 DeepSeek 后运行：

```bash
uv run python scripts/run_extraction_eval.py --mode llm
```

真实模型可能出现：同义症状漏抽、口语否定判断错误、药物剂量跨句绑定错误、品牌名/通用名归一化错误等。

## 校验指标

- **误报率**：clean gold 记录上出现 critical/major 的比例；当前 0/30。
- **拦截率**：向 gold 记录注入伪造药物、错误剂量、伪造过敏，统计规则校验是否命中；当前均为 100%。
- 这些是规则层指标；LLM 校验层需要另建医生标注集评估，不能拿同一批规则指标代替。

## 失败案例怎么讲

`report_failure_cases.md` 会列出每条 case 的漏抽/多抽，例如：

- mock 对“胸口发闷”没有映射到“胸闷”；
- 对“糖尿病也没有”这种后缀否定没有识别；
- 对“老爷子”没有映射到“父亲”；
- 对“心脏超声”没有映射到“心脏彩超”；
- 对品牌药名（如倍他乐克）能通过词典解析，但新药/未登录药名会漏。

面试时可以讲：**模板化样本上规则基线接近满分，但口语挑战集 F1 明显下降；这正说明为什么需要 LLM 抽取、同义词/否定处理和证据回查，而不是只靠正则。**
