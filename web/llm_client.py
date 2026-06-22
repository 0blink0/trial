"""DeepSeek 调用封装（Agent 半真半模板 + 对话共用）。"""

from __future__ import annotations

import json
import os
import re
from collections.abc import AsyncIterator
from typing import Any

from openai import AsyncOpenAI

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash").strip()

SKILL_IDS = ("one_pager", "earnings_review", "theme_pick")
SKILL_DESC = {
    "one_pager": "公司一页纸：快速梳理基本面与产业链",
    "earnings_review": "业绩点评：财报/业绩会要点与预期差",
    "theme_pick": "主题选股：产业链公司与催化",
}


def llm_available() -> bool:
    return bool(DEEPSEEK_API_KEY)


def _client() -> AsyncOpenAI:
    return AsyncOpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)


def _thinking_extra() -> dict[str, Any]:
    """deepseek-v4 系列思考模式（返回 reasoning_content）。"""
    return {"thinking": {"type": "enabled"}}


def _delta_reasoning(delta: Any) -> str:
    return getattr(delta, "reasoning_content", None) or ""


def _delta_content(delta: Any) -> str:
    return getattr(delta, "content", None) or ""


def _parse_json_object(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    return json.loads(raw)


def _facts_context(facts: list[dict[str, Any]]) -> str:
    if not facts:
        return "（未检索到材料）"
    lines = []
    for i, f in enumerate(facts[:6], 1):
        lines.append(
            f"[{i}] ({f.get('doc_type', '')}) {f.get('source_title', '')}\n"
            f"字段：{f.get('field', '')}\n"
            f"摘要：{f.get('snippet', '')[:200]}"
        )
    return "\n\n".join(lines)


async def llm_route_stream(
    user_query: str,
    *,
    forced_skill: str | None = None,
) -> AsyncIterator[tuple[str, Any]]:
    """Router 思考模式：流式 reasoning_content，最后 yield result JSON。"""
    skills_text = "\n".join(f"- {k}: {v}" for k, v in SKILL_DESC.items())
    if forced_skill and forced_skill in SKILL_IDS:
        prompt = f"""你是投研助手的 Router。用户已选定 Skill「{forced_skill}」。

用户要求：{user_query or "综合投研主题"}

在思考中分析用户意图，并规划后续步骤（ES 检索什么、如何写报告）。
最终答案仅输出 JSON（不要 Markdown）：
{{"skill":"{forced_skill}","search_query":"ES短检索词","reason":"一句话任务说明"}}"""
    else:
        prompt = f"""你是投研助手的 Router。

用户要求：{user_query or "综合投研主题"}

可选 Skill：
{skills_text}

在思考中分析意图、选择 Skill、规划后续工具链（ES 检索 → 抽取 → 分析 → 撰写）。
最终答案仅输出 JSON（不要 Markdown）：
{{"skill":"one_pager|earnings_review|theme_pick","search_query":"ES短检索词","reason":"一句话任务说明"}}"""

    stream = await _client().chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        extra_body=_thinking_extra(),
    )
    content_parts: list[str] = []
    async for chunk in stream:
        rc = _delta_reasoning(chunk.choices[0].delta)
        if rc:
            yield ("reasoning", rc)
        c = _delta_content(chunk.choices[0].delta)
        if c:
            content_parts.append(c)

    data = _parse_json_object("".join(content_parts) or "{}")
    skill = str(data.get("skill", forced_skill or "one_pager"))
    if skill not in SKILL_IDS:
        skill = forced_skill or "one_pager"
    search_query = str(data.get("search_query", user_query)).strip() or user_query
    yield (
        "result",
        {
            "skill": skill,
            "search_query": search_query,
            "reason": str(data.get("reason", "")),
            "llm": True,
        },
    )


async def llm_route(
    user_query: str,
    *,
    forced_skill: str | None = None,
) -> dict[str, Any]:
    """Router 降级：非思考模式 JSON（内部备用）。"""
    skills_text = "\n".join(f"- {k}: {v}" for k, v in SKILL_DESC.items())
    if forced_skill and forced_skill in SKILL_IDS:
        system = f"""你是投研助手的 Router。用户已选定 Skill「{forced_skill}」。
请仅提炼 Elasticsearch 检索词 search_query（短关键词，便于搜研报/会议）。
只输出 JSON：{{"skill":"{forced_skill}","search_query":"...","reason":"..."}}"""
    else:
        system = f"""你是投研助手的 Router。根据用户要求选择最合适的 Skill 并提炼 ES 检索词。
可选 Skill：
{skills_text}

只输出 JSON：{{"skill":"one_pager|earnings_review|theme_pick","search_query":"短检索词","reason":"一句话说明"}}"""

    resp = await _client().chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_query or "综合投研主题"},
        ],
        temperature=0.2,
        response_format={"type": "json_object"},
    )
    data = _parse_json_object(resp.choices[0].message.content or "{}")
    skill = str(data.get("skill", forced_skill or "one_pager"))
    if skill not in SKILL_IDS:
        skill = forced_skill or "one_pager"
    search_query = str(data.get("search_query", user_query)).strip() or user_query
    return {
        "skill": skill,
        "search_query": search_query,
        "reason": str(data.get("reason", "")),
        "llm": True,
    }


async def llm_write_stream(
    skill_name: str,
    user_query: str,
    facts: list[dict[str, Any]],
    analysis: dict[str, Any],
) -> AsyncIterator[str]:
    """Writer：流式生成 Markdown 报告（非思考模式，只取 content）。"""
    themes = "、".join(analysis.get("themes") or [])
    evidence_n = analysis.get("evidence_count", len(facts))
    prompt = f"""你是 Writer Agent，输出投研交付物（Markdown，简体中文）。

Skill：{skill_name}
用户要求：{user_query}
核心主题：{themes or "见材料"}
可用证据：{evidence_n} 条

材料（引用时必须用 [1][2] 对应编号）：
{_facts_context(facts)}

要求：
- 用 ## 标题开头，含「任务焦点」「核心观点」「要点摘录」「分析小结」等小节
- 有证据的结论必须标注 [1][2]；无证据处如实说明
- 专业简洁，适合研究员阅读
- 不要输出 JSON"""

    stream = await _client().chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.6,
        stream=True,
    )
    async for chunk in stream:
        delta = _delta_content(chunk.choices[0].delta)
        if delta:
            yield delta
