"""DeepSeek 对话 API + 可选 ES 检索增强。"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from es_api import SearchHit, search

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat").strip()
ES_MIN_SCORE = float(os.environ.get("ES_MIN_SCORE", "13"))

SYSTEM_PROMPT = """你是 Alpha派 / PaiPai 风格的投研助手试用版。
回答要求：
- 使用简体中文，结构清晰，可用 Markdown
- 若提供了「检索上下文」，必须基于上下文回答并标注引用 [1][2]
- 无上下文时如实说明，不要编造具体研报/会议细节
- 语气专业、简洁，适合研究员阅读"""


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(default_factory=list)
    use_es: bool = True


def chat_config() -> dict[str, Any]:
    return {
        "configured": bool(DEEPSEEK_API_KEY),
        "model": DEEPSEEK_MODEL,
        "base_url": DEEPSEEK_BASE_URL,
        "es_min_score": ES_MIN_SCORE,
    }


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _filter_hits_by_score(hits: list[SearchHit], min_top_score: float) -> list[SearchHit]:
    """最高分不足则整轮不召回；其余命中需 >= min_top_score * 0.4。"""
    if not hits or hits[0].score < min_top_score:
        return []
    floor = min_top_score * 0.4
    return [h for h in hits if h.score >= floor][:5]


def _build_es_context(query: str) -> tuple[str, list[dict[str, Any]]]:
    resp = search(q=query, page=1, page_size=5)
    if not resp.ok or not resp.hits:
        return "", []

    hits = _filter_hits_by_score(resp.hits, ES_MIN_SCORE)
    if not hits:
        return "", []

    lines: list[str] = []
    sources: list[dict[str, Any]] = []
    for i, h in enumerate(hits, 1):
        lines.append(
            f"[{i}] ({h.doc_type}) {h.title}\n"
            f"字段：{h.field_name}\n"
            f"摘要：{h.content[:220]}"
        )
        sources.append(
            {
                "ref": i,
                "id": h.id,
                "title": h.title,
                "doc_type": h.doc_type,
                "field_name": h.field_name,
                "content": h.content,
                "source_filename": h.source_filename,
                "created_at": h.created_at,
                "doc_url": f"/api/doc/{h.id}",
            }
        )
    return "\n\n".join(lines), sources


def _to_openai_messages(req: ChatRequest, es_context: str) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if es_context:
        msgs.append(
            {
                "role": "system",
                "content": f"以下是从 Elasticsearch 检索到的相关材料，请优先引用：\n\n{es_context}",
            }
        )
    for m in req.messages[-12:]:
        role = m.role if m.role in ("user", "assistant", "system") else "user"
        content = (m.content or "").strip()
        if content:
            msgs.append({"role": role, "content": content})
    return msgs


async def stream_chat(req: ChatRequest) -> AsyncIterator[str]:
    if not DEEPSEEK_API_KEY:
        yield _sse(
            {
                "type": "error",
                "message": "未配置 DEEPSEEK_API_KEY，请在 tech-demos/.env 中填写后重启 app.py",
            }
        )
        return

    user_msgs = [m for m in req.messages if m.role == "user" and m.content.strip()]
    if not user_msgs:
        yield _sse({"type": "error", "message": "请至少发送一条用户消息"})
        return

    last_query = user_msgs[-1].content.strip()
    es_context = ""
    sources: list[dict[str, Any]] = []
    if req.use_es and last_query:
        es_context, sources = _build_es_context(last_query)
        if sources:
            yield _sse({"type": "sources", "sources": sources, "total": len(sources)})

    client = AsyncOpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    openai_messages = _to_openai_messages(req, es_context)

    try:
        stream = await client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=openai_messages,
            stream=True,
            temperature=0.7,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            if delta:
                yield _sse({"type": "token", "delta": delta})
        yield _sse({"type": "done"})
    except Exception as exc:  # noqa: BLE001
        yield _sse({"type": "error", "message": str(exc)})
