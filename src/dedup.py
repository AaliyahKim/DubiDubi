from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class DedupResult:
    max_similarity: float
    most_similar_row: int | None
    suspected_duplicate: bool
    risk_level: str
    suggestion: str

    def to_dict(self) -> dict[str, object]:
        return {
            "最大相似度": round(self.max_similarity, 4),
            "最相似行号": self.most_similar_row or "",
            "是否疑似重复": "是" if self.suspected_duplicate else "否",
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
                suspected_duplicate=max_similarity >= threshold,
                risk_level=risk_level,
                suggestion=suggestion,
            )
        )
    return results


def append_dedup_columns(
    df: pd.DataFrame,
    title_col: str = "生成标题",
    body_col: str = "生成正文",
    threshold: float = 0.45,
    n: int = 3,
) -> pd.DataFrame:
    result = df.copy()
    texts = (result[title_col].fillna("") + "\n" + result[body_col].fillna("")).tolist()
    dedup_results = [item.to_dict() for item in evaluate_texts(texts, threshold=threshold, n=n)]
    dedup_df = pd.DataFrame(dedup_results)
    return pd.concat([result.reset_index(drop=True), dedup_df.reset_index(drop=True)], axis=1)
