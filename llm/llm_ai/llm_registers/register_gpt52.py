# llm/llm_ai/llm_registers/register_gpt52.py
from __future__ import annotations

from typing import Any

from llm.llm_ai.llm_adapters.openai_responses import OpenAIResponsesAdapter


def register_gpt52(llm_ai: Any) -> None:
    """
    GPT-5.2 を Responses API 経由で登録する（verbosity / reasoning_effort を活かすため）。
    """
    adapter = OpenAIResponsesAdapter(
        name="gpt52",
        model_id="gpt-5.2-chat-latest",
    )

    # gpt52 は既定で少しだけ長めに（必要ならここを調整）
    llm_ai.register_adapter(
        adapter,
        vendor="openai",
        priority=2.0,
        enabled=True,
        params={
            # Responses API: max_output_tokens を使う
            "max_output_tokens": 700,
            "temperature": 0.9,
            # 既定：中くらい（UIで上書き可能）
            "verbosity": "medium",
            "reasoning_effort": "medium",
        },
    )
