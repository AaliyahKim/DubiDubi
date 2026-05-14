from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.data_loader import REQUIRED_COLUMNS, read_data
from src.evaluator import calculate_metrics, process_dataframe, save_result_csv, to_csv_bytes
from src.title_diversity import title_type_max_share


BASE_DIR = Path(__file__).resolve().parent
SAMPLE_PATH = BASE_DIR / "data" / "sample_data_input.csv"
load_dotenv(BASE_DIR / ".env")


st.set_page_config(
    page_title="小红书 AI 文案去重 POC",
    layout="wide",
)

st.title("小红书 AI 文案去重 POC")
st.caption("人设固定 · 卖点结构化 · 路线变量分流 · 模板/大模型生成 · n-gram + 语义相似度去重检测")


with st.sidebar:
    st.header("运行参数")
    generation_mode = st.radio("生成模式", ["模板生成", "大模型生成"], index=0)
    similarity_threshold = st.slider("疑似重复阈值", 0.20, 0.80, 0.45, 0.01)
    ngram_size = st.selectbox("n-gram 粒度", [2, 3, 4, 5], index=1)
    max_rows = st.number_input("最大处理条数（0=不限制）", min_value=0, max_value=100_000, value=0, step=1)
    max_workers = st.number_input("并发数（仅大模型模式生效）", min_value=1, max_value=32, value=1, step=1)
    llm_use_cache = st.toggle("启用 LLM 本地缓存", value=True)
    raw_cache_dir = st.text_input("LLM 缓存目录（相对项目根或绝对路径）", value="outputs/llm_cache")
    enable_semantic = st.toggle("启用语义相似度检测", value=True)
    semantic_threshold = st.slider("语义相似度阈值", 0.30, 0.99, 0.78, 0.01)
    use_sample = st.toggle("使用示例数据", value=False)
    if generation_mode == "大模型生成":
        load_dotenv(BASE_DIR / ".env", override=True)
        if os.getenv("LLM_API_KEY", "").strip():
            st.success(f"已检测到 LLM 配置：{os.getenv('LLM_MODEL', '').strip() or '未填写模型名'}")
        else:
            st.warning("未检测到 LLM_API_KEY，运行时会逐条回退模板生成。")
    st.divider()
    st.write("必需字段")
    st.code("、".join(REQUIRED_COLUMNS), language="text")


uploaded_file = st.file_uploader(
    "上传 data_input 文件",
    type=["csv", "txt", "xlsx", "xls"],
)


def load_input_data() -> pd.DataFrame | None:
    if uploaded_file is not None:
        return read_data(uploaded_file, filename=uploaded_file.name)
    if use_sample:
        return read_data(SAMPLE_PATH)
    return None


try:
    input_df = load_input_data()
except Exception as exc:  # noqa: BLE001 - Streamlit should show readable validation errors.
    st.error(str(exc))
    input_df = None


if input_df is None:
    st.info("请上传文件，或在左侧打开示例数据。")
    st.stop()


st.subheader("原始数据")
st.dataframe(input_df, width="stretch", height=280)

_cache_path = Path(raw_cache_dir).expanduser()
llm_cache_dir = _cache_path if _cache_path.is_absolute() else (BASE_DIR / _cache_path).resolve()

run_clicked = st.button("生成文案并检测重复", type="primary", width="stretch")
if run_clicked or ("result_df" not in st.session_state and use_sample):
    with st.spinner("正在结构化卖点、生成文案并计算相似度..."):
        perf_out: dict = {}
        result_df = process_dataframe(
            input_df,
            similarity_threshold=similarity_threshold,
            ngram_size=int(ngram_size),
            generation_mode=generation_mode,
            max_rows=int(max_rows),
            max_workers=int(max_workers),
            llm_use_cache=llm_use_cache,
            llm_cache_dir=llm_cache_dir,
            enable_semantic=enable_semantic,
            semantic_threshold=float(semantic_threshold),
            perf_out=perf_out,
        )
        output_path = save_result_csv(result_df, BASE_DIR / "outputs")
        st.session_state["result_df"] = result_df
        st.session_state["output_path"] = str(output_path)
        st.session_state["generation_mode"] = generation_mode
        st.session_state["last_perf"] = perf_out


if "result_df" not in st.session_state:
    st.stop()


result_df = st.session_state["result_df"]
metrics = calculate_metrics(result_df)

st.subheader("重复率指标")
col1, col2, col3, col4, col5, col6, col7 = st.columns(7)
col1.metric("生成条数", metrics["total"])
col2.metric("疑似重复数", metrics["suspected_count"])
col3.metric("疑似重复率", f"{metrics['duplicate_rate']:.1%}")
col4.metric("最大 n-gram 相似度", f"{metrics['max_similarity']:.2f}")
col5.metric("POC 评分", metrics["poc_score"])
col6.metric("语义疑似重复数", metrics.get("semantic_suspected_count", 0))
col7.metric("最大语义相似度", f"{metrics.get('max_semantic_similarity', 0.0):.2f}")

st.subheader("性能验收（POC 0.3-A）")
perf = st.session_state.get("last_perf")
if perf:
    sla_seconds = 30.0
    p1, p2, p3, p4, p5, p6 = st.columns(6)
    p1.metric("总处理条数", perf.get("processed_rows", 0))
    p2.metric("总耗时（秒）", f"{perf.get('elapsed_seconds', 0.0):.2f}")
    p3.metric("平均单条耗时（秒）", f"{perf.get('avg_seconds_per_row', 0.0):.3f}")
    p4.metric("LLM 实际调用次数", perf.get("llm_api_calls", 0))
    p5.metric("缓存命中次数", perf.get("llm_cache_hits", 0))
    p6.metric("并发数", perf.get("max_workers_used", 0))
    if float(perf.get("elapsed_seconds", 0.0)) > sla_seconds:
        st.warning("超过 30 秒目标，建议提高并发、开启缓存或使用更快模型。")
else:
    st.caption("请点击「生成文案并检测重复」后，将显示本轮总耗时与 LLM 调用统计。")

if "标题类型" in result_df.columns and title_type_max_share(result_df) > 0.4:
    st.warning("标题类型分布过于集中，建议检查批次或调高模型随机性。")

tabs = st.tabs(["生成结果", "结构化卖点", "路线分布", "下载"])

with tabs[0]:
    display_cols = [
        "原始行号",
        "生成模式",
        "城市分类",
        "导购姓名",
        "DA工号",
        "城市",
        "款号",
        "人设ID",
        "风格",
        "卖点路线",
        "场景变量",
        "文案结构变量",
        "语气变量",
        "模型组合ID",
        "是否 LLM 生成成功",
        "是否命中缓存",
        "LLM 错误信息",
        "标题类型",
        "标题是否重复",
        "标题句式是否相似",
        "内容角度",
        "使用主卖点",
        "使用辅卖点",
        "小红书质量理由",
        "人设使用说明",
        "生成标题",
        "生成正文",
        "正文字数",
        "是否内容偏短",
        "是否卖点弱",
        "是否缺少场景",
        "是否缺少搭配建议",
        "是否出现禁用词",
        "是否泄露内部信息",
        "是否人设植入生硬",
        "最大相似度",
        "最相似行号",
        "最大语义相似度",
        "语义最相似行号",
        "最相似文本摘要",
        "语义超阈",
        "是否疑似重复",
        "重复原因",
        "重复风险",
        "处理建议",
    ]
    existing_cols = [col for col in display_cols if col in result_df.columns]
    st.dataframe(result_df[existing_cols], width="stretch", height=420)

with tabs[1]:
    detail_cols = [
        "原始行号",
        "款号",
        "必买理由",
        "卖点摘要",
        "主卖点名称",
        "主卖点类型",
        "主卖点用户价值",
        "辅卖点名称",
        "结构化卖点JSON",
    ]
    st.dataframe(result_df[[col for col in detail_cols if col in result_df.columns]], width="stretch", height=420)

with tabs[2]:
    route_df = pd.DataFrame(
        [{"卖点路线": k, "数量": v} for k, v in metrics.get("route_distribution", {}).items()]
    )
    model_df = pd.DataFrame(
        [{"模型组合": k, "数量": v} for k, v in metrics.get("model_distribution", {}).items()]
    )
    left, right = st.columns(2)
    with left:
        st.write("卖点路线分布")
        st.bar_chart(route_df, x="卖点路线", y="数量")
    with right:
        st.write("模型组合分布")
        st.bar_chart(model_df, x="模型组合", y="数量")

with tabs[3]:
    st.write(f"已保存结果：`{st.session_state.get('output_path', '')}`")
    st.download_button(
        "下载 CSV 结果",
        data=to_csv_bytes(result_df),
        file_name="xhs_copy_dedup_result.csv",
        mime="text/csv",
        width="stretch",
    )
