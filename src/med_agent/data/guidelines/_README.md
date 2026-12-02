# 指南样例库说明

本目录中的 `.md` 文件是**演示用指南摘录**，不是完整指南，不能用于临床决策。
正式使用时请用医院获授权的指南 PDF 替换/扩充语料。

## 当前样例

| 文件 | 指南 | 来源 |
| --- | --- | --- |
| `hypertension_2024.md` | 中国高血压防治指南（2024年修订版） | [365医学网指南条目](https://m.365yixue.com/detail/article/5EA3AA67-3D77-4654-9F7E-81A6DACF2BBE) |
| `lipids_2023.md` | 中国血脂管理指南（2023年） | [中华心血管病杂志](https://cs.medjournals.cn/article/doi/full/10.3760/cma.j.cn112148-20230119-00038) |
| `scad_2018.md` | 稳定性冠心病诊断与治疗指南（2018） | [中华心血管病杂志](https://cs.medjournals.cn/article/en/doi/full/10.3760/cma.j.issn.0253-3758.2018.09.004) |

## 增加自己的指南

### 方式一：Markdown

在 `data/guidelines/` 下新建 `.md` 文件，格式：

```markdown
---
guideline: 指南名称
guideline_family: 高血压
year: 2024
society: 制定机构
source_url: https://...
---

## 章节名

正文……（推荐意见尽量保留“Ⅰ，A”这样的推荐等级/证据级别）
```

`guideline_family` 用于最新版本过滤；同一 family 默认只检索最新 `year`。

重新启动服务，或调用 `get_retriever.cache_clear()` 后重建索引。

### 方式二：PDF

```bash
uv sync --extra pdf
uv run python scripts/ingest_guidelines.py path/to/guideline.pdf \
  --title "指南名称" --year 2024 --society "制定机构" \
  --source-url "https://..."
```

脚本会在本目录生成 `.jsonl` 分块文件，并在启动时自动加载。

## 注意

- 不要提交受版权限制的指南全文到公开仓库；`data/guidelines/raw/` 已在 `.gitignore` 中。
- 指南更新后建议保留旧版本文件名并在元数据中标注年份，避免新旧推荐混用。
- 回答中的页码/章节信息取决于 PDF 元数据与解析质量，正式使用前应抽样核对。
