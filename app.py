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
    page_title="小红书 AI 文案-POC",
    layout="wide",
)

st.title("小红书 AI 文案-POC")
st.markdown(
    "基于商品必买理由与导购固定人设，自动生成小红书文案，并通过字面重复、语义相似度和定向重写机制降低内容重复。"
)


def _repeat_risk_status_label(row: pd.Series) -> str:
    """业务演示用：弱化「最终是否通过」，突出去重与重写叙事。"""
    rw = str(row.get("是否触发重写", "否") or "否").strip()
    if rw == "是":
        return "已重写"
    sus = str(row.get("是否疑似重复", "否") or "否").strip() if "是否疑似重复" in row.index else "否"
    if sus == "是":
        return "需关注"
    final = (
        str(row.get("最终是否通过", "否") or "否").strip()
        if "最终是否通过" in row.index
        else "否"
    )
    if final != "是":
        return "需关注"
    return "低风险"


def _business_body_length_status(tech_status: str) -> str:
    """技术列「正文长度状态」→ 业务可读：合格 / 略短 / 超长。"""
    s = str(tech_status or "").strip()
    if s == "合格":
        return "合格"
    if s == "正文超长":
        return "超长"
    if s in ("略短", "内容偏短"):
        return "略短"
    return "—"


def _guide_display_cell(row: pd.Series) -> str:
    name = str(row.get("导购姓名", "") or "").strip()
    da = str(row.get("DA工号", "") or "").strip()
    gid = str(row.get("导购ID", "") or "").strip() if "导购ID" in row.index else ""
    if name and da:
        return f"{name}（{da}）"
    if da:
        return da
    if gid:
        return gid
    if name:
        return name
    return str(row.get("人设ID", "") or "").strip() or "—"


def _business_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """业务演示用列（不改写底层 result_df）。"""
    main_sp = "使用主卖点" if "使用主卖点" in df.columns else "主卖点名称"
    cols: dict[str, object] = {
        "导购标识或导购ID": df.apply(_guide_display_cell, axis=1),
        "款号": df["款号"] if "款号" in df.columns else "",
        "标题": df["生成标题"] if "生成标题" in df.columns else "",
        "正文": df["生成正文"] if "生成正文" in df.columns else "",
        "主卖点": df[main_sp] if main_sp in df.columns else "",
        "内容角度": df["内容角度"] if "内容角度" in df.columns else "",
        "重复原因": df["重复原因"] if "重复原因" in df.columns else "",
        "是否重写": df["是否触发重写"] if "是否触发重写" in df.columns else "否",
        "重复风险状态": df.apply(_repeat_risk_status_label, axis=1),
    }
    if "正文字数" in df.columns:
        cols["正文字数"] = df["正文字数"]
    if "正文长度状态" in df.columns:
        cols["正文长度状态"] = df["正文长度状态"].astype(str).map(_business_body_length_status)
    return pd.DataFrame(cols)


def _rewrite_explain_table(df: pd.DataFrame) -> pd.DataFrame:
    """去重与重写说明 Tab。"""
    base_cols = ["重复原因", "重写前标题", "重写后标题", "重写前正文", "重写后正文"]
    avail = [c for c in base_cols if c in df.columns]
    if not avail:
        return pd.DataFrame()
    view = df[avail].copy()
    if "生成标题" in df.columns and "重写后标题" in view.columns:
        t = view["重写后标题"].fillna("").astype(str).str.strip()
        view["重写后标题"] = t.where(t != "", df["生成标题"].reindex(view.index))
    if "生成正文" in df.columns and "重写后正文" in view.columns:
        b = view["重写后正文"].fillna("").astype(str).str.strip()
        view["重写后正文"] = b.where(b != "", df["生成正文"].reindex(view.index))
    view["重复风险状态"] = df.apply(_repeat_risk_status_label, axis=1)
    return view


def _business_demo_metrics(df: pd.DataFrame, perf: dict | None, metrics: dict) -> tuple[int, int, float, int, float, float]:
    """业务演示模式顶部指标（与 calculate_metrics 口径一致）。"""
    total = int(len(df))
    suspected = int(metrics.get("suspected_count", 0))
    dup_rate = float(metrics.get("duplicate_rate", 0.0) or 0.0)
    max_sem = float(metrics.get("max_semantic_similarity", 0.0) or 0.0)
    if total == 0:
        return 0, 0, 0.0, 0, max_sem, 0.0
    if "是否触发重写" in df.columns:
        auto_rw = int((df["是否触发重写"].astype(str).str.strip() == "是").sum())
    else:
        auto_rw = 0
    elapsed = float(perf.get("elapsed_seconds", 0.0) or 0.0) if perf else 0.0
    return total, suspected, dup_rate, auto_rw, max_sem, elapsed


def _internal_rule_pass_stats(df: pd.DataFrame) -> tuple[int, float]:
    n = int(len(df))
    if n == 0 or "最终是否通过" not in df.columns:
        return 0, 0.0
    ok = int((df["最终是否通过"].astype(str).str.strip() == "是").sum())
    return ok, ok / n


with st.sidebar:
    st.header("运行参数")
    display_mode = st.radio("展示模式", ["业务演示模式", "技术验证模式"], index=0, horizontal=True)
    generation_mode = st.radio("生成模式", ["模板生成", "大模型生成"], index=0)
    similarity_threshold = st.slider("疑似重复阈值", 0.20, 0.80, 0.45, 0.01)
    ngram_size = st.selectbox("n-gram 粒度", [2, 3, 4, 5], index=1)
    max_rows = st.number_input("最大处理条数（0=不限制）", min_value=0, max_value=100_000, value=0, step=1)
    max_workers = st.number_input("并发数（仅大模型模式生效）", min_value=1, max_value=32, value=1, step=1)
    llm_use_cache = st.toggle("启用 LLM 本地缓存", value=True)
    raw_cache_dir = st.text_input("LLM 缓存目录（相对项目根或绝对路径）", value="outputs/llm_cache")
    enable_semantic = st.toggle("启用语义相似度检测", value=True)
    semantic_threshold = st.slider("语义相似度阈值", 0.30, 0.99, 0.78, 0.01)
    st.divider()
    st.subheader("POC 0.3-B 定向重写")
    rewrite_trigger_mode = st.radio("重写触发模式", ["严格", "宽松"], index=0, horizontal=True)
    enable_directed_rewrite = st.toggle("启用定向重写", value=True)
    max_rewrite_attempts = st.number_input("最大重写次数", min_value=0, max_value=2, value=1, step=1)
    show_rewrite_diff = st.toggle("展示重写前后对比", value=True)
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
            enable_directed_rewrite=enable_directed_rewrite,
            max_rewrite_attempts=int(max_rewrite_attempts),
            rewrite_trigger_mode=rewrite_trigger_mode,
        )
        output_path = save_result_csv(result_df, BASE_DIR / "outputs")
        st.session_state["result_df"] = result_df
        st.session_state["output_path"] = str(output_path)
        st.session_state["generation_mode"] = generation_mode
        st.session_state["show_rewrite_diff"] = show_rewrite_diff
        st.session_state["last_perf"] = perf_out


if "result_df" not in st.session_state:
    st.stop()


result_df = st.session_state["result_df"]
metrics = calculate_metrics(result_df)
perf = st.session_state.get("last_perf")
tech_mode = display_mode == "技术验证模式"

if tech_mode:
    st.subheader("重复率指标")
    col1, col2, col3, col4, col5, col6, col7 = st.columns(7)
    col1.metric("生成条数", metrics["total"])
    col2.metric("疑似重复数", metrics["suspected_count"])
    col3.metric("疑似重复率", f"{metrics['duplicate_rate']:.1%}")
    col4.metric("最大 n-gram 相似度", f"{metrics['max_similarity']:.2f}")
    col5.metric("POC 评分", metrics["poc_score"])
    col6.metric("语义疑似重复数", metrics.get("semantic_suspected_count", 0))
    col7.metric("最大语义相似度", f"{metrics.get('max_semantic_similarity', 0.0):.2f}")
    i_ok, i_rate = _internal_rule_pass_stats(result_df)
    ic1, ic2 = st.columns(2)
    ic1.metric("内部规则通过数", i_ok)
    ic2.metric("内部规则通过率", f"{i_rate:.1%}")
    st.caption(
        "该指标为 POC 内部质量与去重规则的综合判断结果，不代表小红书官方审核结果。"
    )
else:
    st.subheader("核心指标")
    total, suspected, dup_rate, auto_rw, max_sem, elapsed = _business_demo_metrics(
        result_df, perf, metrics
    )
    b1, b2, b3, b4, b5, b6 = st.columns(6)
    b1.metric("生成条数", total)
    b2.metric("疑似重复数", suspected)
    b3.metric("疑似重复率", f"{dup_rate:.1%}")
    b4.metric("自动重写数", auto_rw)
    b5.metric("最大语义相似度", f"{max_sem:.2f}")
    b6.metric("总耗时（秒）", f"{elapsed:.2f}")

if tech_mode:
    st.subheader("性能验收（POC 0.3-A / 0.3-B）")
    if perf:
        sla_seconds = 30.0
        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric("总处理条数", perf.get("processed_rows", 0))
        r2.metric("初次生成耗时（秒）", f"{perf.get('initial_elapsed_seconds', perf.get('elapsed_seconds', 0.0)):.2f}")
        r3.metric("重写耗时（秒）", f"{perf.get('rewrite_elapsed_seconds', 0.0):.2f}")
        r4.metric("总耗时（秒）", f"{perf.get('elapsed_seconds', 0.0):.2f}")
        r5.metric("重写条数", perf.get("rewrite_row_count", 0))
        r6, r7, r8, r9, r10 = st.columns(5)
        r6.metric("重写触发率", f"{float(perf.get('rewrite_trigger_rate', 0.0)):.1%}")
        r7.metric("初次生成 LLM 调用", perf.get("llm_gen_api_calls", 0))
        r8.metric("重写 LLM 调用", perf.get("llm_rewrite_api_calls", 0))
        r9.metric("总 LLM 调用", perf.get("llm_api_calls", 0))
        r10.metric("生成缓存命中", perf.get("llm_gen_cache_hits", 0))
        r11, r12, r13, r14, r15 = st.columns(5)
        r11.metric("重写缓存命中", perf.get("llm_rewrite_cache_hits", 0))
        r12.metric("缓存命中合计", perf.get("llm_cache_hits", 0))
        r13.metric("平均单条耗时（秒）", f"{perf.get('avg_seconds_per_row', 0.0):.3f}")
        r14.metric("生成并发数", perf.get("max_workers_used", 0))
        r15.metric("重写并发数", perf.get("rewrite_max_workers_used", 0))
        r16, r17 = st.columns(2)
        r16.metric("标题类型种数", perf.get("title_type_distinct_count", ""))
        r17.metric("标题类型最大占比", f"{float(perf.get('title_type_max_share', 0.0)):.1%}")
        if float(perf.get("elapsed_seconds", 0.0)) > sla_seconds:
            st.warning("超过 30 秒目标，建议提高并发、开启缓存或使用更快模型。")
        rw_n = int(perf.get("rewrite_row_count", 0) or 0)
        rw_rate = float(perf.get("rewrite_trigger_rate", 0.0) or 0.0)
        if rw_n > 10:
            st.warning("重写触发过多（>10 条），建议提高 n-gram/语义阈值或确认已使用「严格」模式。")
        if rw_rate > 0.3:
            st.warning(f"重写触发率较高（{rw_rate:.1%}），建议提高阈值或切换「严格」模式。")
    else:
        st.caption("请点击「生成文案并检测重复」后，将显示本轮总耗时与 LLM 调用统计。")

if tech_mode and "标题类型" in result_df.columns and title_type_max_share(result_df) > 0.4:
    st.warning("标题类型分布过于集中，建议检查批次或调高模型随机性。")

if tech_mode and st.session_state.get("show_rewrite_diff") and "是否触发重写" in result_df.columns:
    rw_df = result_df[result_df["是否触发重写"].astype(str).eq("是")]
    if not rw_df.empty:
        with st.expander("重写前后对比（仅触发重写的行）", expanded=False):
            for _, rr in rw_df.iterrows():
                st.markdown(f"**原始行号 {rr.get('原始行号', '')}** · {rr.get('重写原因', '')}")
                c1, c2 = st.columns(2)
                with c1:
                    st.caption("重写前")
                    st.write(rr.get("重写前标题", ""))
                    st.write(rr.get("重写前正文", ""))
                with c2:
                    st.caption("重写后")
                    st.write(rr.get("重写后标题", "") or rr.get("生成标题", ""))
                    st.write(rr.get("重写后正文", "") or rr.get("生成正文", ""))
                st.divider()

if tech_mode:
    tabs = st.tabs(["生成结果", "结构化卖点", "路线分布", "下载"])
else:
    tabs = st.tabs(["业务结果", "去重与重写说明", "下载"])

with tabs[0]:
    if tech_mode:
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
            "标题结构类型",
            "正文结构类型",
            "emoji使用方式",
            "标题是否重复",
            "标题句式是否相似",
            "内容角度",
            "主卖点",
            "使用主卖点",
            "使用辅卖点",
            "小红书质量理由",
            "人设使用说明",
            "生成标题",
            "生成正文",
            "正文字数",
            "是否内容偏短",
            "是否正文超长",
            "正文长度状态",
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
            "建议优化说明",
            "标题本地优化",
            "是否触发重写",
            "重写原因",
            "重写次数",
            "重写前标题",
            "重写前正文",
            "重写后标题",
            "重写后正文",
            "重写后最大 n-gram 相似度",
            "重写后最大语义相似度",
            "最终是否通过",
        ]
        existing_cols = [col for col in display_cols if col in result_df.columns]
        st.dataframe(result_df[existing_cols], width="stretch", height=420)
    else:
        st.dataframe(_business_summary_table(result_df), width="stretch", height=420)

if tech_mode:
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
else:
    with tabs[1]:
        ex = _rewrite_explain_table(result_df)
        if ex.empty:
            st.info("当前结果中暂无可展示的去重与重写说明列。")
        else:
            st.dataframe(ex, width="stretch", height=420)

    with tabs[2]:
        st.write(f"已保存结果：`{st.session_state.get('output_path', '')}`")
        st.download_button(
            "下载 CSV 结果",
            data=to_csv_bytes(result_df),
            file_name="xhs_copy_dedup_result.csv",
            mime="text/csv",
            width="stretch",
        )
