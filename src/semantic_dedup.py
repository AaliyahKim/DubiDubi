from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _summarize(text: str, max_len: int = 80) -> str:
    t = " ".join(str(text).split())
    if len(t) <= max_len:
        return t
    return t[: max_len - 1].rstrip() + "…"


def evaluate_semantic_similarity(
    texts: list[str],
    *,
    summary_max_len: int = 80,
) -> list[dict[str, object]]:
    """
    TF-IDF（字符 n-gram）+ 余弦相似度，批内两两比较。
    返回每条相对于「其他行」的最大语义相似度、语义最相似行号（1-based）、对方文本摘要。
    """
    n = len(texts)
    empty_row: dict[str, object] = {
        "最大语义相似度": 0.0,
        "语义最相似行号": "",
        "最相似文本摘要": "",
    }
    if n == 0:
        return []
    if n == 1:
        return [empty_row.copy()]

    # 避免空串导致 vectorizer 异常
    cleaned = [t if str(t).strip() else " " for t in texts]

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 4),
        min_df=1,
        max_df=1.0,
    )
    try:
        matrix = vectorizer.fit_transform(cleaned)
    except ValueError:
        return [empty_row.copy() for _ in texts]

    sim = cosine_similarity(matrix)
    np.fill_diagonal(sim, 0.0)

    out: list[dict[str, object]] = []
    for i in range(n):
        scores = sim[i]
        j = int(np.argmax(scores))
        max_s = float(scores[j])
        if max_s <= 0.0:
            out.append(empty_row.copy())
            continue
        peer_text = texts[j] if j < len(texts) else ""
        out.append(
            {
                "最大语义相似度": round(max_s, 4),
                "语义最相似行号": j + 1,
                "最相似文本摘要": _summarize(peer_text, summary_max_len),
            }
        )
    return out
