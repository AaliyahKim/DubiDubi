# 小红书 AI 文案-POC

Streamlit 应用：结构化卖点、模板或 OpenAI 兼容接口大模型生成文案、**n-gram 字面相似度 + TF-IDF 语义相似度** 与重复风险提示。

**文案与 Prompt 策略**见 [PROMPT_STRATEGY.md](PROMPT_STRATEGY.md)（源码锚点：`src/prompt_rules.py`、`src/copy_generator.py`）。**小红书正文**在 POC 中按「去空白字符数」统计：**建议 60～100 字，最多不超过 100 字**；结果表含 `正文字数`、`正文长度状态`、`是否正文超长`、`是否内容偏短`。

## 环境

- Python 3.12+（推荐）
- 依赖见 `requirements.txt`（含 **scikit-learn**，用于 POC 0.3-A 语义相似度）

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 运行

```bash
streamlit run app.py
```

## POC 0.3-A：语义相似度（已实现）

- 侧栏可开关 **启用语义相似度检测**（默认开），并调节 **语义相似度阈值**（默认 **0.78**）。
- 与原有 **n-gram 阈值**（「疑似重复阈值」滑块）独立；**是否疑似重复** 为 **标题完全重复**、**n-gram ≥ 阈值**、**语义 ≥ 阈值** 三者的 **OR**。
- 结果表：**最大相似度** / **最相似行号** 仍表示 **n-gram** 邻居；另含 **最大语义相似度**、**语义最相似行号**、**最相似文本摘要**、**重复原因**、**语义超阈** 等。
- **POC 0.3-B**：批内 **定向重写**（重复/质量触发时换表达，见 `src/rewrite_pipeline.py`、`POC_PROGRESS.md`）。

## 性能验收（POC 0.3-A）

- **目标**：约 30 条数据、**大模型生成 + 语义检测** 时，总耗时尽量 **≤ 30 秒**（受模型与网络影响，为验收参考）。
- **页面**：每次完整跑批后展示总处理条数、总耗时、平均单条耗时、LLM 实际调用次数、缓存命中次数、有效并发数；超过 30 秒给出优化提示。
- **命令行基准**（需 `.env` 与网络）：

```bash
python3 scripts/benchmark_30_rows.py
python3 scripts/benchmark_30_rows.py --workers 6 --rows 30
```

## 环境变量（`.env`）

| 变量 | 说明 |
|------|------|
| `LLM_API_KEY` | OpenAI 兼容 API 密钥 |
| `LLM_BASE_URL` | 可选，自定义网关 |
| `LLM_MODEL` | 模型名，例如 `qwen-plus` |
| `LLM_TIMEOUT` | 可选，请求超时秒数，默认 `30` |

## 侧栏参数说明

- **最大处理条数**：`0` 表示处理全部行；大于 `0` 时仅处理上传/示例数据的前 N 行，便于压测与联调。
- **并发数**：仅在「大模型生成」模式下生效，使用线程池并发请求；模板模式固定为单线程。
- **启用 LLM 本地缓存**：命中时跳过网络请求，结果表会显示「是否命中缓存」。缓存键为 `LLM_MODEL` 与完整用户 prompt 的 SHA-256。
- **LLM 缓存目录**：相对项目根目录的路径或绝对路径；默认 `outputs/llm_cache`。缓存文件为单条 JSON（`*.json`），勿手动混入不可解析内容。
- **启用语义相似度检测** / **语义相似度阈值**：见上节 POC 0.3-A。

## 离线检查

```bash
python3 -m compileall -x '/\.venv/' -q .
python3 scripts/verify_semantic_dedup.py
python3 scripts/verify_body_length_limit.py
python3 scripts/verify_copy_structure_diversity.py
```

可选：使用示例 CSV 跑通 LLM 与缓存（需有效 `.env`）：

```bash
.venv/bin/python scripts/verify_llm_batch.py
```
