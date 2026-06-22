#!/usr/bin/env python3
"""技术组件试用页：ECharts、TipTap、ES 虚拟列表、多 Agent 编排、PaiPai 对话等。"""

from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

# 加载 tech-demos/.env（API Key 等）
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from agent_workflow import list_skills, run_workflow_stream
from chat_api import ChatRequest, chat_config, stream_chat
from es_api import (
    CursorSearchResponse,
    SearchResponse,
    StatsResponse,
    get_document,
    health,
    search,
    search_with_cursor,
    stats,
)

STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Tech Demos")
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/echarts")
def echarts_page() -> FileResponse:
    return FileResponse(STATIC / "echarts.html")


@app.get("/tiptap")
def tiptap_page() -> FileResponse:
    return FileResponse(STATIC / "tiptap.html")


@app.get("/feed")
def feed_page() -> FileResponse:
    return FileResponse(STATIC / "feed.html")


@app.get("/agents")
def agents_page() -> FileResponse:
    return FileResponse(STATIC / "agents.html")


@app.get("/chat")
def chat_page() -> FileResponse:
    return FileResponse(STATIC / "chat.html")


@app.get("/api/health")
def api_health() -> dict:
    return health()


@app.get("/api/stats", response_model=StatsResponse)
def api_stats() -> StatsResponse:
    return stats()


@app.get("/api/search", response_model=SearchResponse)
def api_search(
    q: str = Query("", description="搜索关键词"),
    doc_type: str = Query("", description="文档类型"),
    page: int = Query(1, ge=1),
    page_size: int = Query(40, ge=1, le=50),
) -> SearchResponse:
    return search(q=q, doc_type=doc_type, page=page, page_size=page_size)


@app.get("/api/search_cursor", response_model=CursorSearchResponse)
def api_search_cursor(
    q: str = Query("", description="搜索关键词"),
    doc_type: str = Query("", description="文档类型"),
    cursor: str | None = Query(None, description="基于 search_after 的游标"),
    page_size: int = Query(40, ge=1, le=50),
) -> CursorSearchResponse:
    """基于 search_after 的搜索接口，用于无限滚动 / 百万级列表演示。"""
    return search_with_cursor(q=q, doc_type=doc_type, cursor=cursor, page_size=page_size)


@app.get("/api/doc/{doc_id}")
def api_doc(doc_id: str) -> dict:
    """获取单条 ES 文档原文（引用溯源）。"""
    return get_document(doc_id)


@app.get("/api/agent/skills")
def api_agent_skills() -> dict:
    return {"skills": list_skills()}


@app.get("/api/agent/run")
async def api_agent_run(
    skill: str = Query("one_pager", description="Skill ID"),
    q: str = Query("", description="检索主题/公司/关键词"),
) -> StreamingResponse:
    """SSE 流式推送多 Agent 协作过程。"""
    return StreamingResponse(
        run_workflow_stream(skill=skill, query=q),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/chat/config")
def api_chat_config() -> dict:
    return chat_config()


@app.post("/api/chat/stream")
async def api_chat_stream(req: ChatRequest) -> StreamingResponse:
    """DeepSeek 多轮对话，SSE 流式返回 token。"""
    return StreamingResponse(
        stream_chat(req),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8766)
