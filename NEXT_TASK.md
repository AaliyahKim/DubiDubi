# 下一步

- **POC 0.3-B**：定向重写（按重复原因换变量、`rewrite_copy_llm`、重写后复检与轮次上限）。
- 当前 **POC 0.3-A** 仅语义检测与 OR 判重，无自动改写；**性能验收**已在页面与 `process_dataframe(..., perf_out=)` 中提供耗时与 LLM 计数，可用 `scripts/benchmark_30_rows.py` 压测约 30 条。
