# 小红书 AI 文案去重 POC

Streamlit 应用：结构化卖点、模板或 OpenAI 兼容接口大模型生成文案、n-gram 相似度与重复风险提示。

## 环境

- Python 3.12+（推荐）
- 依赖见 `requirements.txt`

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 运行

```bash
streamlit run app.py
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

## 离线检查

```bash
.venv/bin/python -m compileall .
```

可选：使用示例 CSV 跑通 LLM 与缓存（需有效 `.env`）：

```bash
.venv/bin/python scripts/verify_llm_batch.py
```
