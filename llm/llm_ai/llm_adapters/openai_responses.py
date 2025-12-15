# llm/llm_ai/llm_adapters/openai_responses.py
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import os
import logging

from openai import OpenAI as OpenAIClient

from llm.llm_ai.llm_adapters.base import BaseLLMAdapter
from llm.llm_ai.llm_adapters.utils import normalize_max_tokens

logger = logging.getLogger(__name__)


def _extract_text_from_responses(resp: Any) -> str:
    """
    OpenAI Responses API の返答からテキストを取り出す。
    SDK/レスポンス形状差分に強くしておく。
    """
    # 新しめSDK: resp.output_text が便利
    t = getattr(resp, "output_text", None)
    if isinstance(t, str) and t.strip():
        return t

    # output 配列を辿る
    out = getattr(resp, "output", None)
    if isinstance(out, list):
        chunks: List[str] = []
        for item in out:
            content = getattr(item, "content", None)
            if isinstance(content, list):
                for c in content:
                    # c.type == "output_text" の想定
                    text = getattr(c, "text", None)
                    if isinstance(text, str) and text:
                        chunks.append(text)
        if chunks:
            return "".join(chunks)

    # 最終保険: dict化
    if isinstance(resp, dict):
        ot = resp.get("output_text")
        if isinstance(ot, str):
            return ot

        out2 = resp.get("output")
        if isinstance(out2, list):
            chunks2: List[str] = []
            for item in out2:
                content2 = item.get("content") if isinstance(item, dict) else None
                if isinstance(content2, list):
                    for c in content2:
                        if isinstance(c, dict) and isinstance(c.get("text"), str):
                            chunks2.append(c["text"])
            if chunks2:
                return "".join(chunks2)

    return ""


def _extract_usage_from_responses(resp: Any) -> Optional[Dict[str, Any]]:
    u = getattr(resp, "usage", None)
    if isinstance(u, dict):
        return u
    # SDKオブジェクトでも dict 風に扱える場合がある
    try:
        if u is not None:
            return dict(u)  # type: ignore[arg-type]
    except Exception:
        pass
    return None


def _messages_to_input(messages: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """
    Chat messages（role/content）を Responses の input 形式へ。
    ここは互換優先で「input=[{role, content}]」に寄せる。
    """
    out: List[Dict[str, Any]] = []
    for m in messages:
        role = str(m.get("role") or "user")
        content = m.get("content")
        if content is None:
            content = m.get("text")
        if not isinstance(content, str):
            content = "" if content is None else str(content)
        out.append({"role": role, "content": content})
    return out


class OpenAIResponsesAdapter(BaseLLMAdapter):
    """
    OpenAI Responses API 用アダプタ（gpt52向け）。
    - verbosity / reasoning_effort を安全に取り込む
    - SDK差分で落ちても、落ち方を穏当にする
    """

    def __init__(
        self,
        *,
        name: str,
        model_id: str,
        env_key: str = "OPENAI_API_KEY",
    ) -> None:
        self.name = name
        self.model_id = model_id

        api_key = os.getenv(env_key, "")
        self._client: Optional[OpenAIClient] = (
            OpenAIClient(api_key=api_key) if api_key else None
        )

    def call(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        if self._client is None:
            raise RuntimeError(f"{self.name}: OpenAI API キーが設定されていません。")

        # Lyra 内部用キーワードは削除
        for k in ("mode", "judge_mode"):
            kwargs.pop(k, None)

        # gpt52向け追加（UI/Emotionから来る想定）
        verbosity = kwargs.pop("verbosity", None)
        reasoning_effort = kwargs.pop("reasoning_effort", None)

        # 既存のmax_tokens系の吸収（utilsは dictを更新する）
        normalize_max_tokens(kwargs)

        # Responses API では max_output_tokens が基本
        # （Lyra側から max_completion_tokens/max_tokens が来たらここで吸う）
        max_out = None
        if "max_output_tokens" in kwargs:
            max_out = kwargs.pop("max_output_tokens", None)
        elif "max_completion_tokens" in kwargs:
            max_out = kwargs.pop("max_completion_tokens", None)
        elif "max_tokens" in kwargs:
            max_out = kwargs.pop("max_tokens", None)

        if max_out is not None:
            try:
                max_out = int(max_out)
            except Exception:
                max_out = None

        # input へ変換
        input_payload = _messages_to_input(messages)

        # Responses API payload
        payload: Dict[str, Any] = {
            "model": self.model_id,
            "input": input_payload,
        }
        if max_out is not None:
            payload["max_output_tokens"] = max_out

        # temperature などは kwargsからそのまま
        # （ただし Responses が受け付けない物もあり得るので TypeError で落ちたら除去）
        payload.update(kwargs)

        # verbosity（low/medium/high）
        if isinstance(verbosity, str) and verbosity in ("low", "medium", "high"):
            payload["verbosity"] = verbosity

        # reasoning_effort（low/medium/high）→ reasoning={"effort": "..."}
        if isinstance(reasoning_effort, str) and reasoning_effort in ("low", "medium", "high"):
            payload["reasoning"] = {"effort": reasoning_effort}

        last_exc: Optional[Exception] = None

        # 互換性確保：TypeError になりがちなキーを段階的に落として再試行
        drop_keys_try = [
            ["verbosity", "reasoning"],  # まず新規系を落としてみる
            ["temperature", "top_p", "presence_penalty", "frequency_penalty"],  # 次に味付け系
        ]

        for attempt in range(3):
            try:
                resp = self._client.responses.create(**payload)
                text = _extract_text_from_responses(resp)
                usage = _extract_usage_from_responses(resp)
                return text, usage
            except TypeError as e:
                last_exc = e
                msg = str(e)
                logger.warning("%s: Responses call TypeError: %s", self.name, msg)

                if attempt < len(drop_keys_try):
                    for k in drop_keys_try[attempt]:
                        if k in payload:
                            payload.pop(k, None)
                    continue

                break
            except Exception as e:
                last_exc = e
                logger.exception("%s: Responses call failed (attempt=%s)", self.name, attempt + 1)

        raise RuntimeError(f"{self.name}: OpenAI Responses call failed after retry: {last_exc}")
