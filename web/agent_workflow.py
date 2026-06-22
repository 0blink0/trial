"""多 Agent 协作编排：半真半模板 — Router/Thinker/Writer 走 DeepSeek，其余规则 + 真实 ES。"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from es_api import search
from llm_client import llm_available, llm_route_stream, llm_write_stream

SKILLS: dict[str, dict[str, Any]] = {
    "one_pager": {
        "name": "公司一页纸",
        "desc": "3 分钟梳理主题/公司基本面",
        "agents": ["router", "planner", "retrieval", "extract", "analysis", "writer", "qa"],
    },
    "earnings_review": {
        "name": "业绩点评",
        "desc": "财报季自动生成点评草稿",
        "agents": ["router", "planner", "retrieval", "extract", "analysis", "writer", "qa"],
    },
    "theme_pick": {
        "name": "主题选股",
        "desc": "按主题整理产业链公司与催化",
        "agents": ["router", "planner", "retrieval", "extract", "analysis", "writer", "qa"],
    },
}

AGENT_META: dict[str, dict[str, str]] = {
    "router": {"label": "Router", "role": "意图识别 / 任务规划 / Skill 路由"},
    "planner": {"label": "Planner", "role": "任务拆解与步骤编排"},
    "retrieval": {"label": "Retrieval", "role": "ES 多路召回"},
    "extract": {"label": "Extract", "role": "结构化要点抽取"},
    "analysis": {"label": "Analysis", "role": "归纳分析与对比"},
    "thinker": {"label": "Thinker", "role": "（已并入 Router 任务规划）"},
    "writer": {"label": "Writer", "role": "DeepSeek 流式撰写 / 模板降级"},
    "qa": {"label": "QA", "role": "引用溯源与质检"},
}


def list_skills() -> list[dict[str, Any]]:
    return [
        {"id": sid, "name": meta["name"], "desc": meta["desc"], "agents": meta["agents"]}
        for sid, meta in SKILLS.items()
    ]


def route_skill(query: str, default: str = "one_pager") -> str:
    """根据用户问题粗匹配 Skill（对话页 Agent 模式 auto 路由）。"""
    q = (query or "").strip()
    if not q:
        return default if default in SKILLS else "one_pager"
    if any(k in q for k in ("业绩", "财报", "营收", "净利润", "业绩会", "季报", "年报")):
        return "earnings_review"
    if any(k in q for k in ("选股", "产业链", "主题", "标的池", "催化", "相关公司")):
        return "theme_pick"
    if any(k in q for k in ("一页纸", "基本面", "速览", "梳理")):
        return "one_pager"
    return default if default in SKILLS else "one_pager"


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


async def _pause(ms: int = 400) -> None:
    await asyncio.sleep(ms / 1000)


def _agent_event(
    event_type: str,
    agent: str,
    *,
    message: str = "",
    output: dict[str, Any] | None = None,
    duration_ms: int = 0,
) -> dict[str, Any]:
    meta = AGENT_META[agent]
    payload: dict[str, Any] = {
        "type": event_type,
        "agent": agent,
        "label": meta["label"],
        "role": meta["role"],
    }
    if message:
        payload["message"] = message
    if output is not None:
        payload["output"] = output
    if duration_ms:
        payload["duration_ms"] = duration_ms
    return payload


def _run_retrieval(query: str, skill: str) -> dict[str, Any]:
    doc_type = ""
    if skill == "earnings_review":
        doc_type = "meeting"
    resp = search(q=query, doc_type=doc_type, page=1, page_size=8)
    hits = [
        {
            "id": h.id,
            "title": h.title,
            "doc_type": h.doc_type,
            "field_name": h.field_name,
            "content": h.content[:200],
            "source_filename": h.source_filename,
            "created_at": h.created_at,
            "score": h.score,
        }
        for h in resp.hits
    ]
    return {
        "ok": resp.ok,
        "message": resp.message,
        "total": resp.total,
        "took_ms": resp.took_ms,
        "hits": hits,
    }


def _extract_facts(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    facts: list[dict[str, Any]] = []
    for h in hits[:6]:
        facts.append(
            {
                "source_id": h["id"],
                "source_title": h["title"],
                "doc_type": h["doc_type"],
                "field": h["field_name"],
                "snippet": h["content"][:160],
                "content": h["content"],
                "source_filename": h["source_filename"],
                "created_at": h["created_at"],
                "score": h.get("score", 0),
            }
        )
    return facts


def _analyze(facts: list[dict[str, Any]], query: str, skill: str) -> dict[str, Any]:
    by_type: dict[str, int] = {}
    fields: list[str] = []
    for f in facts:
        by_type[f["doc_type"]] = by_type.get(f["doc_type"], 0) + 1
        if f["field"] not in fields:
            fields.append(f["field"])

    themes: list[str] = []
    joined = " ".join(f["snippet"] for f in facts)
    for kw in ("AI 算力", "光模块", "半导体", "管理费", "业绩报酬", "白酒", "茅台"):
        if kw.replace(" ", "") in joined.replace(" ", "") or kw in query:
            themes.append(kw)
    if not themes:
        themes = [query or "综合主题"]

    return {
        "doc_type_breakdown": by_type,
        "related_fields": fields[:5],
        "themes": themes[:4],
        "evidence_count": len(facts),
        "skill": skill,
    }


def _build_sources(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from urllib.parse import quote

    sources: list[dict[str, Any]] = []
    for i, f in enumerate(facts[:5], 1):
        title = f["source_title"]
        sources.append(
            {
                "ref": i,
                "id": f["source_id"],
                "title": title,
                "doc_type": f["doc_type"],
                "field_name": f["field"],
                "content": f.get("content") or f["snippet"],
                "source_filename": f.get("source_filename", ""),
                "created_at": f.get("created_at", ""),
                "score": f.get("score", 0),
                "doc_url": f"/api/doc/{f['source_id']}",
                "list_url": f"/feed?q={quote(title[:40])}",
            }
        )
    return sources


def _write_report(
    skill: str,
    query: str,
    facts: list[dict[str, Any]],
    analysis: dict[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    skill_name = SKILLS[skill]["name"]
    sources = _build_sources(facts)

    themes = "、".join(analysis["themes"])
    breakdown = " · ".join(f"{k}:{v}" for k, v in analysis["doc_type_breakdown"].items()) or "无"

    bullets = "\n".join(
        f"- **{f['field']}**（{f['doc_type']}）<sup>[{i}]</sup>：{f['snippet'][:80]}…"
        for i, f in enumerate(facts[:4], 1)
    )

    if skill == "earnings_review":
        title = f"## {query or '标的'} 业绩点评（草稿）"
        focus = "结合近期业绩会纪要与研报，梳理经营要点与市场预期差异。"
    elif skill == "theme_pick":
        title = f"## 主题选股：{query or themes}"
        focus = "沿产业链梳理相关公司与催化，供进一步尽调。"
    else:
        title = f"## {query or '主题'} 一页纸（草稿）"
        focus = "快速梳理基本面、产业链位置与近期研究观点。"

    report = f"""{title}

> **Skill：** {skill_name} ｜ **证据：** {analysis['evidence_count']} 条 ｜ **来源分布：** {breakdown}

### 任务焦点
{focus}

### 核心主题
{themes}

### 要点摘录
{bullets}

### 分析小结
1. 检索到 **{analysis['evidence_count']}** 条相关材料，覆盖 {breakdown}
2. 关联字段：{', '.join(analysis['related_fields']) or '—'}
3. 建议下一步：点击引用标记 **[1][2]** 或底部来源 chip，在右侧查看原文

---
*半真半模板：Router/Thinker/Writer 优先 DeepSeek；Retrieval 为真实 Elasticsearch。*
"""
    return report, sources


def _generate_thinking(
    skill: str,
    query: str,
    facts: list[dict[str, Any]],
    analysis: dict[str, Any],
    retrieval: dict[str, Any],
) -> str:
    skill_name = SKILLS[skill]["name"]
    themes = "、".join(analysis["themes"]) or query or "综合主题"
    breakdown = "、".join(f"{k}×{v}" for k, v in analysis["doc_type_breakdown"].items()) or "暂无"
    samples = "\n".join(
        f"  - [{f['doc_type']}] {f['source_title']}：{f['snippet'][:50]}…"
        for f in facts[:3]
    )
    total = retrieval.get("total", len(facts))

    if skill == "earnings_review":
        goal = "写一份业绩点评草稿，突出经营节奏与预期差"
    elif skill == "theme_pick":
        goal = "沿主题梳理产业链公司与催化，而不是单家公司深度"
    else:
        goal = "输出一页纸式基本面速览，让读者 3 分钟建立认知"

    return f"""先理解用户要什么：Skill={skill_name}，检索词「{query or themes}」。
任务目标：{goal}

第一步，看证据够不够：
- ES 命中 {total} 条，本次纳入 {len(facts)} 条
- 来源结构：{breakdown}
- 主题线索：{themes}

第二步，快速扫关键片段：
{samples or "  - （无命中，需要降级为泛化模板）"}

第三步，组织写作框架：
- 先写任务焦点（读者为什么要看）
- 再列核心主题（不超过 3 个）
- 要点摘录必须带引用编号 [1][2]
- 最后给可执行的下一步

第四步，自检：
- 是否每个结论都能追溯到 meeting/report？
- 是否避免无来源的臆测？
→ 思考完成，开始流式写入交付物。
"""


def _qa_check(report: str, sources: list[dict[str, Any]], facts: list[dict[str, Any]]) -> dict[str, Any]:
    issues: list[str] = []
    if not facts:
        issues.append("未检索到证据，报告可信度低")
    if not sources:
        issues.append("缺少引用来源")
    if len(report) < 80:
        issues.append("交付物过短")
    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "citation_count": len(sources),
        "checks": ["引用数量", "证据非空", "输出长度"],
    }


async def _emit_thinking_stream(thinking: str, *, stage: str = "router") -> AsyncIterator[str]:
    yield _sse({"type": "thinking_stream_start", "thinking": thinking, "llm": False, "stage": stage})
    await _pause(60)


async def _emit_writer_stream(report: str, *, llm: bool = False) -> AsyncIterator[str]:
    """模板模式：下发完整报告，由前端定时器模拟 token 流。"""
    yield _sse(
        {"type": "writer_stream_start", "report": report, "total_chars": len(report), "llm": llm}
    )
    await _pause(80)


async def run_workflow_stream(skill: str, query: str) -> AsyncIterator[str]:
    task_id = uuid.uuid4().hex[:12]
    query = (query or "").strip()
    requested_skill = skill
    use_llm = llm_available()

    if skill == "auto" or skill not in SKILLS:
        skill = route_skill(query)
    skill_meta = SKILLS[skill]

    yield _sse(
        {
            "type": "task_start",
            "task_id": task_id,
            "skill": skill,
            "skill_name": skill_meta["name"],
            "requested_skill": requested_skill,
            "query": query,
            "agents": skill_meta["agents"],
            "llm_enabled": use_llm,
        }
    )

    context: dict[str, Any] = {"query": query, "skill": skill, "llm": use_llm}

    # Router — 意图识别 + 任务规划（思考过程在此展示，无 Key 时关键词降级）
    t0 = time.perf_counter()
    yield _sse(
        _agent_event(
            "agent_start",
            "router",
            message="分析意图并规划任务…" if use_llm else "关键词匹配 Skill…",
        )
    )
    router_output: dict[str, Any] = {"llm": False}
    planning = ""
    router_llm = False
    if use_llm:
        try:
            forced = requested_skill if requested_skill in SKILLS else None
            yield _sse(
                {"type": "thinking_stream_start", "thinking": "", "llm": True, "stage": "router"}
            )
            parts: list[str] = []
            route: dict[str, Any] | None = None
            async for kind, payload in llm_route_stream(query, forced_skill=forced):
                if kind == "reasoning":
                    parts.append(payload)
                    yield _sse({"type": "thinking_token", "delta": payload})
                elif kind == "result":
                    route = payload
            planning = "".join(parts)
            if planning:
                yield _sse(
                    {
                        "type": "thinking_stream_end",
                        "thinking": planning,
                        "llm": True,
                        "stage": "router",
                    }
                )
            if route:
                skill = route["skill"]
                skill_meta = SKILLS[skill]
                context["skill"] = skill
                routed_query = route["search_query"] or query
                router_output = route
                router_llm = True
                route_msg = f"任务规划完成 →「{skill_meta['name']}」，检索词：{routed_query}"
                if route.get("reason"):
                    route_msg += f"（{route['reason']}）"
            else:
                raise ValueError("Router 未返回有效结果")
        except Exception as exc:  # noqa: BLE001
            routed_query = query or {"one_pager": "AI 算力", "earnings_review": "业绩会", "theme_pick": "光模块"}[skill]
            route_msg = f"LLM 失败，关键词降级 →「{skill_meta['name']}」：{exc}"
    else:
        await _pause(200)
        routed_query = query or {"one_pager": "AI 算力", "earnings_review": "业绩会", "theme_pick": "光模块"}[skill]
        route_msg = f"路由至 Skill「{skill_meta['name']}」，检索词：{routed_query}"
        if requested_skill == "auto":
            route_msg = f"自动识别 → {skill_meta['name']}，检索词：{routed_query}"
        planning = (
            f"用户要求：{query or routed_query}\n"
            f"匹配 Skill：{skill_meta['name']}\n"
            f"检索词：{routed_query}\n"
            f"执行计划：ES 召回 → 抽取要点 → 主题分析 → Writer 撰写 → QA 质检"
        )
        async for ev in _emit_thinking_stream(planning, stage="router"):
            yield ev

    context["routed_query"] = routed_query
    context["planning"] = planning
    router_output.setdefault("skill", skill)
    router_output.setdefault("query", routed_query)
    router_output["planning_chars"] = len(planning)
    yield _sse(
        _agent_event(
            "agent_done",
            "router",
            message=route_msg,
            output=router_output,
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
    )

    # Planner
    t0 = time.perf_counter()
    yield _sse(_agent_event("agent_start", "planner", message="拆解为 5 步串联任务流…"))
    await _pause(300)
    steps = [
        "Retrieval：ES 关键词召回",
        "Extract：抽取标题/字段/摘要",
        "Analysis：主题归纳与分布统计",
        "Writer：DeepSeek 流式撰写报告",
        "QA：引用与完整性检查",
    ]
    yield _sse(
        _agent_event(
            "agent_done",
            "planner",
            message="已生成执行计划",
            output={"steps": steps},
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
    )

    # Retrieval (real ES)
    t0 = time.perf_counter()
    yield _sse(_agent_event("agent_start", "retrieval", message="调用 Elasticsearch 召回…"))
    await _pause(200)
    retrieval = _run_retrieval(context["routed_query"], skill)
    context["retrieval"] = retrieval
    msg = (
        f"命中 {retrieval['total']} 条，本页取 {len(retrieval['hits'])} 条（ES took {retrieval['took_ms']} ms）"
        if retrieval["ok"]
        else f"检索失败：{retrieval['message']}"
    )
    yield _sse(
        _agent_event(
            "agent_done",
            "retrieval",
            message=msg,
            output=retrieval,
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
    )

    # Extract
    t0 = time.perf_counter()
    yield _sse(_agent_event("agent_start", "extract", message="从召回结果抽取结构化要点…"))
    await _pause(450)
    facts = _extract_facts(retrieval["hits"])
    context["facts"] = facts
    yield _sse(
        _agent_event(
            "agent_done",
            "extract",
            message=f"抽取 {len(facts)} 条事实片段",
            output={"facts": facts},
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
    )

    # Analysis
    t0 = time.perf_counter()
    yield _sse(_agent_event("agent_start", "analysis", message="归纳主题、统计来源分布…"))
    await _pause(500)
    analysis = _analyze(facts, context["routed_query"], skill)
    context["analysis"] = analysis
    yield _sse(
        _agent_event(
            "agent_done",
            "analysis",
            message=f"识别主题：{'、'.join(analysis['themes'])}",
            output=analysis,
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
    )

    # Writer — DeepSeek 流式撰写（无 Key 时模板；不再单独展示 Thinker）
    t0 = time.perf_counter()
    sources = _build_sources(facts)
    context["sources"] = sources
    writer_llm = False
    report = ""
    yield _sse(
        _agent_event(
            "agent_start",
            "writer",
            message="DeepSeek 流式撰写 Markdown…" if use_llm else "按模板生成 Markdown…",
        )
    )
    if use_llm:
        try:
            yield _sse({"type": "writer_stream_start", "report": "", "total_chars": 0, "llm": True})
            parts: list[str] = []
            async for delta in llm_write_stream(
                skill_meta["name"], query or context["routed_query"], facts, analysis
            ):
                parts.append(delta)
                yield _sse({"type": "writer_token", "delta": delta})
            report = "".join(parts)
            writer_llm = bool(report.strip())
            if writer_llm:
                yield _sse(
                    {"type": "writer_stream_end", "report": report, "total_chars": len(report)}
                )
                await _pause(40)
        except Exception:  # noqa: BLE001
            report = ""
            writer_llm = False

    if not writer_llm:
        await _pause(150)
        report, sources = _write_report(skill, context["routed_query"], facts, analysis)
        context["sources"] = sources
        async for chunk_event in _emit_writer_stream(report):
            yield chunk_event

    context["report"] = report

    yield _sse(
        _agent_event(
            "agent_done",
            "writer",
            message=f"交付物已生成（{'LLM 流式' if writer_llm else '模板'} · {len(report)} 字）",
            output={"chars": len(report), "llm": writer_llm},
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
    )

    # QA
    t0 = time.perf_counter()
    yield _sse(_agent_event("agent_start", "qa", message="检查引用与输出完整性…"))
    await _pause(350)
    qa = _qa_check(report, sources, facts)
    yield _sse(
        _agent_event(
            "agent_done",
            "qa",
            message="质检通过" if qa["passed"] else f"发现问题：{'; '.join(qa['issues'])}",
            output=qa,
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
    )

    yield _sse(
        {
            "type": "task_done",
            "task_id": task_id,
            "report": report,
            "planning": context.get("planning", ""),
            "thinking": context.get("planning", ""),
            "sources": sources,
            "citations": sources,
            "qa_passed": qa["passed"],
            "llm_enabled": use_llm,
        }
    )
