# 评测失败案例（自动生成）

- 抽取模式：`mock`
- 样本数：30
- 字段级 Precision / Recall / F1：0.990 / 1.000 / 0.995
- clean 记录误报：0/30

> 说明：mock 模式使用与模板相近的规则抽取，分数是合成数据上的上限参考，不代表真实临床性能。配置 DeepSeek 后用 `--mode llm` 跑真实抽取指标。
> 第 5 组变体是口语化挑战集（同义症状/品牌药名/后缀否定/家属称谓/检查别名）。

- fake_drug 拦截率：30/30 = 100.0%
- wrong_dose 拦截率：30/30 = 100.0%
- fake_allergy 拦截率：30/30 = 100.0%

## 抽取失败案例

### htn_05 · 高血压随访
- 漏抽：`aux:心脏彩超`、`condition_neg:糖尿病`、`family:父亲:高血压`、`symptom:头晕`
- 多抽：`condition_pos:糖尿病`

### cad_05 · 稳定性冠心病随访
- 漏抽：`aux:心脏彩超`、`cc_duration:1个月`、`condition_neg:高血压`、`family:父亲:冠心病`、`symptom:胸痛`、`symptom:胸闷`
- 多抽：`condition_pos:高血压`

### af_05 · 心房颤动随访
- 漏抽：`aux:心脏彩超`、`cc_duration:2周`、`condition_neg:高血压`、`family:母亲:房颤`、`symptom:心悸`、`symptom:心慌`
- 多抽：`condition_pos:高血压`

### hf_05 · 心力衰竭随访
- 漏抽：`aux:心脏彩超`、`cc_duration:1个月`、`condition_neg:高血压`、`family:父亲:心衰`、`symptom:气短`、`symptom:水肿`
- 多抽：`condition_pos:高血压`

### lipids_05 · 血脂异常随访
- 漏抽：`cc_duration:1年`、`condition_neg:高血压`、`condition_pos:高脂血症`、`family:父亲:高血脂`、`symptom:头晕`
- 多抽：`condition_pos:高血压`

### pci_05 · PCI术后随访
- 漏抽：`cc_duration:1个月`、`condition_neg:高血压`、`family:父亲:冠心病`、`symptom:胸闷`
- 多抽：`condition_pos:高血压`
