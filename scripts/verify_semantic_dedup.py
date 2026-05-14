#!/usr/bin/env python3
"""验证 TF-IDF 语义相似度：近义句应高于无关句。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.semantic_dedup import evaluate_semantic_similarity  # noqa: E402


def main() -> None:
    similar_a = "这件T恤夏天通勤很透气，棉质贴肤不闷汗，配西装裤也利落。"
    similar_b = "夏天上班穿这件短袖挺凉快，纯棉贴着皮肤舒服，搭西裤也精神。"
    unrelated = "这款跑鞋缓震不错，周末五公里慢跑膝盖压力小，码数略大半码。"

    batch_similar = [similar_a, similar_b]
    out_sim = evaluate_semantic_similarity(batch_similar)
    s01 = float(out_sim[0]["最大语义相似度"])
    s10 = float(out_sim[1]["最大语义相似度"])
    print("--- 近义组（期望相似度较高）---")
    print("行0 vs 行1 最大语义相似度:", s01)
    print("行1 vs 行0 最大语义相似度:", s10)
    print("语义最相似行号:", out_sim[0]["语义最相似行号"], out_sim[1]["语义最相似行号"])
    print("摘要0:", out_sim[0]["最相似文本摘要"])
    print("摘要1:", out_sim[1]["最相似文本摘要"])

    assert s01 > 0.06, "近义两句语义相似度应明显高于随机噪声"
    assert s10 > 0.06

    batch_mixed = [similar_a, unrelated]
    out_mix = evaluate_semantic_similarity(batch_mixed)
    m01 = float(out_mix[0]["最大语义相似度"])
    m10 = float(out_mix[1]["最大语义相似度"])
    print("\n--- 无关组（期望相似度较低）---")
    print("行0 最大语义相似度:", m01)
    print("行1 最大语义相似度:", m10)

    assert m01 < s01, "无关内容相对近义组语义相似度应更低"
    assert m10 < s10

    print("\nverify_semantic_dedup: 全部断言通过。")


if __name__ == "__main__":
    main()
