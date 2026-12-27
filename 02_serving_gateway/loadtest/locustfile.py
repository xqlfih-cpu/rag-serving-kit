"""
Locust load test script for 02_serving_gateway (live vLLM or mock SSE gateway).

Usage:
  pip install locust
  locust -f 02_serving_gateway/loadtest/locustfile.py --host http://127.0.0.1:8089
"""
from __future__ import annotations

import random
from locust import HttpUser, between, task

HOT_PROMPTS = [
    "试用期最长不能超过几个月？",
    "未签书面劳动合同满一年有什么法律后果？",
    "经济补偿金 N+1 中的 +1 是什么意思？",
    "年休假未休满如何折算工资？",
]


class GatewayUser(HttpUser):
    wait_time = between(0.2, 0.8)

    @task(3)
    def chat_stream_hot(self) -> None:
        """Simulate repeated hot queries (tests SQLite TTL cache + SSE replay)."""
        q = random.choice(HOT_PROMPTS)
        self.client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": q}],
                "temperature": 0.0,
                "max_tokens": 128,
                "stream": True,
            },
            headers={"X-Client-ID": f"locust-hot-{random.randint(1, 8)}"},
            name="/v1/chat/completions [hot-sse]",
        )

    @task(2)
    def chat_stream_unique(self) -> None:
        """Simulate unique queries (cache miss -> primary upstream)."""
        q = f"请总结第 {random.randint(1, 999999)} 条合规条款的核心风险点"
        self.client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": q}],
                "temperature": 0.1,
                "max_tokens": 128,
                "stream": True,
            },
            headers={"X-Client-ID": f"locust-uniq-{random.randint(1, 16)}"},
            name="/v1/chat/completions [cold-sse]",
        )

    @task(1)
    def rag_grounded_stream(self) -> None:
        """Test 01_rag_engine + 02_serving_gateway grounded streaming bridge."""
        self.client.post(
            "/v1/rag/stream",
            json={"query": random.choice(HOT_PROMPTS), "mode": "hybrid_rerank", "stream": True},
            headers={"X-Client-ID": f"locust-rag-{random.randint(1, 8)}"},
            name="/v1/rag/stream",
        )
