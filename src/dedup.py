from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from src.semantic_dedup import evaluate_semantic_similarity


@dataclass(frozen=True)
class DedupResult:
    max_similarity: float
    most_similar_row: int | None
    risk_level: str
    suggestion: str

    def to_dict(self) -> dict[str, object]:
        return {
            "最大相似度": round(self.max_similarity, 4),
            "最相似行号": self.most_similar_row or "",
            "重复风险": self.risk_level,
            "处理建议": self.suggestion,
        }


def normalize_for_similarity(text: object) -> str:
    raw = "" if text is None else str(text).lower()
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", raw)


def ngrams(text: object, n: int = 3) -> set[str]:
    normalized = normalize_for_similarity(text)
    if not normalized:
        return set()
    if len(normalized) <= n:
        return {normalized}
    return {normalized[i : i + n] for i in range(len(normalized) - n + 1)}


def ngram_similarity(left: object, right: object, n: int = 3) -> float:
    left_grams = ngrams(left, n)
    right_grams = ngrams(right, n)
    if not left_grams and not right_grams:
        return 1.0
    if not left_grams or not right_grams:
        return 0.0
    return len(left_grams & right_grams) / len(left_grams | right_grams)


def build_suggestion(similarity: float, threshold: float) -> tuple[str, str]:
    high_threshold = max(0.68, threshold + 0.18)
    if similarity >= high_threshold:
        return "高", "高风险：更换卖点路线、场景变量和开头结构后重写。"
    if similarity >= threshold:
        return "中", "中风险：保留核心卖点，改写开头、场景和导购人设表达。"
    return "低", "通过：可进入结果池，后续与历史库继续比对。"


def evaluate_texts(texts: list[str], threshold: float = 0.45, n: int = 3) -> list[DedupResult]:
    """仅 n-gram 批内两两比较；疑似重复由 append_dedup_columns 综合判定。"""
    results: list[DedupResult] = []
    for index, text in enumerate(texts):
        max_similarity = 0.0
        most_similar_row: int | None = None
        for other_index, other_text in enumerate(texts):
            if index == other_index:
                continue
            similarity = ngram_similarity(text, other_text, n=n)
            if similarity > max_similarity:
                max_similarity = similarity
                most_similar_row = other_index + 1

        risk_level, suggestion = build_suggestion(max_similarity, threshold)
        results.append(
            DedupResult(
                max_similarity=max_similarity,
                most_similar_row=most_similar_row,
                risk_level=risk_level,
                suggestion=suggestion,
            )
        )
    return results


def _normalize_title_key(title: object) -> str:
    return re.sub(r"\s+", "", str(title or "").strip().lower())


def _title_exact_duplicate(titles: list[str], index: int) -> bool:
    key = _normalize_title_key(titles[index])
    if not key:
        return False
    for j, other in enumerate(titles):
        if j == index:
            continue
        if _normalize_title_key(other) == key:
            return True
    return False


def _merge_duplicate_verdict(
    *,
    title_dup: bool,
    ngram_sim: float,
    ngram_threshold: float,
    semantic_sim: float,
    semantic_threshold: float,
    semantic_enabled: bool,
) -> tuple[bool, str]:
    ngram_hit = ngram_sim >= ngram_threshold
    semantic_hit = semantic_enabled and (semantic_sim >= semantic_threshold)
    suspected = title_dup or ngram_hit or semantic_hit
    parts: list[str] = []
    if title_dup:
        parts.append("标题完全重复")
    if ngram_hit:
        parts.append("n-gram相似")
    if semantic_hit:
        parts.append("语义相似")
    reason = "；".join(parts) if parts else "无"
    return suspected, reason


def append_dedup_columns(
    df: pd.DataFrame,
    title_col: str = "生成标题",
    body_col: str = "生成正文",
    ngram_threshold: float = 0.45,
    n: int = 3,
    *,
    enable_semantic: bool = True,
    semantic_threshold: float = 0.78,
) -> pd.DataFrame:
    result = df.copy()
    _dedup_cols = [
        "最大相似度",
        "最相似行号",
        "重复风险",
        "处理建议",
        "最大语义相似度",
        "语义最相似行号",
        "最相似文本摘要",
        "语义超阈",
        "是否疑似重复",
        "重复原因",
    ]
    for c in _dedup_cols:
        if c in result.columns:
            result = result.drop(columns=[c])
    texts = (result[title_col].fillna("") + "\n" + result[body_col].fillna("")).tolist()
    titles = result[title_col].fillna("").astype(str).tolist()

    ngram_rows = [item.to_dict() for item in evaluate_texts(texts, threshold=ngram_threshold, n=n)]
    ngram_df = pd.DataFrame(ngram_rows)

    if enable_semantic:
        sem_rows = evaluate_semantic_similarity(texts)
        sem_df = pd.DataFrame(sem_rows)
        sem_df["语义超阈"] = (sem_df["最大语义相似度"].astype(float) >= semantic_threshold).map({True: "是", False: "否"})
    else:
        sem_df = pd.DataFrame(
            {
                "最大语义相似度": [0.0] * len(texts),
                "语义最相似行号": [""] * len(texts),
                "最相似文本摘要": [""] * len(texts),
                "语义超阈": ["不适用"] * len(texts),
            }
        )

    merged = pd.concat([result.reset_index(drop=True), ngram_df.reset_index(drop=True), sem_df.reset_index(drop=True)], axis=1)

    suspected_list: list[str] = []
    reason_list: list[str] = []
    for i in range(len(merged)):
        title_dup = _title_exact_duplicate(titles, i)
        n_sim = float(merged.loc[i, "最大相似度"])
        s_sim = float(merged.loc[i, "最大语义相似度"])
        suspected, reason = _merge_duplicate_verdict(
            title_dup=title_dup,
            ngram_sim=n_sim,
            ngram_threshold=ngram_threshold,
            semantic_sim=s_sim,
            semantic_threshold=semantic_threshold,
            semantic_enabled=enable_semantic,
        )
        suspected_list.append("是" if suspected else "否")
        reason_list.append(reason)

        sug = str(merged.loc[i, "处理建议"])
        if enable_semantic and suspected and (s_sim >= semantic_threshold) and not (n_sim >= ngram_threshold):
            merged.loc[i, "处理建议"] = sug + "（语义与其他稿接近；定向重写见 POC 0.3-B。）"

    merged["是否疑似重复"] = suspected_list
    merged["重复原因"] = reason_list

    return merged
