"""大模型调用与缓存命中计数（生成 / 重写分账，供 evaluator / copy_generator 共用）。"""
from __future__ import annotations

import threading


class LLMPerfCounters:
    """线程安全：区分初次生成与定向重写的 API 次数与缓存命中。"""

    __slots__ = ("_lock", "_gen_api", "_rewrite_api", "_gen_cache", "_rewrite_cache")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._gen_api = 0
        self._rewrite_api = 0
        self._gen_cache = 0
        self._rewrite_cache = 0

    @property
    def llm_gen_api_calls(self) -> int:
        with self._lock:
            return int(self._gen_api)

    @property
    def llm_rewrite_api_calls(self) -> int:
        with self._lock:
            return int(self._rewrite_api)

    @property
    def llm_api_calls(self) -> int:
        """初次生成 + 重写，兼容旧 perf 字段名。"""
        with self._lock:
            return int(self._gen_api + self._rewrite_api)

    @property
    def llm_gen_cache_hits(self) -> int:
        with self._lock:
            return int(self._gen_cache)

    @property
    def llm_rewrite_cache_hits(self) -> int:
        with self._lock:
            return int(self._rewrite_cache)

    @property
    def llm_cache_hits(self) -> int:
        """生成 + 重写缓存命中，兼容旧 perf 字段名。"""
        with self._lock:
            return int(self._gen_cache + self._rewrite_cache)

    def record_gen_api_call(self) -> None:
        with self._lock:
            self._gen_api += 1

    def record_rewrite_api_call(self) -> None:
        with self._lock:
            self._rewrite_api += 1

    def record_gen_cache_hit(self) -> None:
        with self._lock:
            self._gen_cache += 1

    def record_rewrite_cache_hit(self) -> None:
        with self._lock:
            self._rewrite_cache += 1

    # 兼容旧调用点（默认计入生成阶段）
    def record_api_call(self) -> None:
        self.record_gen_api_call()

    def record_cache_hit(self) -> None:
        self.record_gen_cache_hit()
