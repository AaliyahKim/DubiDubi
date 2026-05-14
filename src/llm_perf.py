"""大模型调用与缓存命中计数（供 evaluator / copy_generator 共用，避免循环依赖）。"""
from __future__ import annotations

import threading


class LLMPerfCounters:
    """线程安全：统计大模型实际 HTTP 调用次数与缓存命中次数（仅成功走缓存解析）。"""

    __slots__ = ("_lock", "llm_api_calls", "llm_cache_hits")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_api_calls = 0
        self.llm_cache_hits = 0

    def record_api_call(self) -> None:
        with self._lock:
            self.llm_api_calls += 1

    def record_cache_hit(self) -> None:
        with self._lock:
            self.llm_cache_hits += 1
