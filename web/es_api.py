"""Elasticsearch 代理 API（与 elasticsearch-quickstart 共用索引）。"""

from __future__ import annotations

import os

from elasticsearch import Elasticsearch
from pydantic import BaseModel

ES_URL = os.environ.get("ES_URL", "http://localhost:9200")
INDEX = os.environ.get("ES_INDEX", "contract_reports_demo")

es = Elasticsearch(ES_URL, request_timeout=15)


class SearchHit(BaseModel):
    id: str
    score: float
    doc_type: str
    field_name: str
    title: str
    content: str
    title_highlight: str | None = None
    content_highlight: str | None = None
    source_filename: str
    created_at: str


class SearchResponse(BaseModel):
    query: str
    total: int
    page: int
    page_size: int
    total_pages: int
    hits: list[SearchHit]
    ok: bool = True
    message: str = ""
    took_ms: int = 0


class CursorSearchResponse(BaseModel):
    query: str
    total: int
    page_size: int
    hits: list[SearchHit]
    next_cursor: str | None = None
    ok: bool = True
    message: str = ""
    took_ms: int = 0


class AggBucket(BaseModel):
    key: str
    count: int


class StatsResponse(BaseModel):
    total_docs: int
    by_type: list[AggBucket]
    cluster_status: str
    es_version: str
    index: str
    ok: bool = True
    message: str = ""


def health() -> dict:
    try:
        if not es.ping():
            return {"ok": False, "message": "Elasticsearch 未响应，请先 docker compose up -d"}
        return {"ok": True, "message": "connected"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "message": str(exc)}


def stats() -> StatsResponse:
    try:
        if not es.indices.exists(index=INDEX):
            return StatsResponse(
                total_docs=0,
                by_type=[],
                cluster_status="unknown",
                es_version="-",
                index=INDEX,
                ok=False,
                message=f"索引 {INDEX} 不存在，请运行: cd elasticsearch-quickstart && python demo.py",
            )
        count = es.count(index=INDEX)["count"]
        agg = es.search(
            index=INDEX,
            size=0,
            aggs={"by_type": {"terms": {"field": "doc_type", "size": 20}}},
        )
        buckets = [
            AggBucket(key=b["key"], count=b["doc_count"])
            for b in agg["aggregations"]["by_type"]["buckets"]
        ]
        health_resp = es.cluster.health()
        version = es.info()["version"]["number"]
        return StatsResponse(
            total_docs=count,
            by_type=buckets,
            cluster_status=health_resp["status"],
            es_version=version,
            index=INDEX,
        )
    except Exception as exc:  # noqa: BLE001
        return StatsResponse(
            total_docs=0,
            by_type=[],
            cluster_status="error",
            es_version="-",
            index=INDEX,
            ok=False,
            message=str(exc),
        )


def search(
    q: str = "",
    doc_type: str = "",
    page: int = 1,
    page_size: int = 40,
) -> SearchResponse:
    query_text = (q or "").strip()
    page_size = min(max(page_size, 1), 50)
    from_ = (page - 1) * page_size

    try:
        if not es.indices.exists(index=INDEX):
            return SearchResponse(
                query=query_text,
                total=0,
                page=page,
                page_size=page_size,
                total_pages=0,
                hits=[],
                ok=False,
                message=f"索引 {INDEX} 不存在，请运行 elasticsearch-quickstart/demo.py",
            )

        if query_text:
            must: list[dict] = [
                {
                    "multi_match": {
                        "query": query_text,
                        "fields": ["title^2", "content", "field_name"],
                        "type": "best_fields",
                    }
                }
            ]
        else:
            must = [{"match_all": {}}]

        filters: list[dict] = []
        if doc_type.strip():
            filters.append({"term": {"doc_type": doc_type.strip()}})

        body_query: dict = {"bool": {"must": must}}
        if filters:
            body_query["bool"]["filter"] = filters

        resp = es.search(
            index=INDEX,
            query=body_query,
            from_=from_,
            size=page_size,
            sort=[{"_score": "desc"}, {"created_at": "desc"}],
            highlight={
                "pre_tags": ["<mark>"],
                "post_tags": ["</mark>"],
                "fields": {
                    "title": {"number_of_fragments": 0},
                    "content": {"fragment_size": 120, "number_of_fragments": 1},
                    "field_name": {"number_of_fragments": 0},
                },
            },
        )

        total = resp["hits"]["total"]["value"]
        total_pages = (total + page_size - 1) // page_size if total else 0
        took_ms = int(resp.get("took", 0))
        hits: list[SearchHit] = []
        for hit in resp["hits"]["hits"]:
            src = hit["_source"]
            hl = hit.get("highlight", {})
            hits.append(
                SearchHit(
                    id=str(hit["_id"]),
                    score=float(hit.get("_score") or 0),
                    doc_type=str(src.get("doc_type", "")),
                    field_name=str(src.get("field_name", "")),
                    title=str(src.get("title", "")),
                    content=str(src.get("content", "")),
                    title_highlight=(hl.get("title") or [None])[0],
                    content_highlight=(hl.get("content") or [None])[0],
                    source_filename=str(src.get("source_filename", "")),
                    created_at=str(src.get("created_at", "")),
                )
            )

        return SearchResponse(
            query=query_text,
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
            hits=hits,
            took_ms=took_ms,
        )
    except Exception as exc:  # noqa: BLE001
        return SearchResponse(
            query=query_text,
            total=0,
            page=page,
            page_size=page_size,
            total_pages=0,
            hits=[],
            ok=False,
            message=str(exc),
        )


def search_with_cursor(
    q: str = "",
    doc_type: str = "",
    cursor: str | None = None,
    page_size: int = 40,
) -> CursorSearchResponse:
    """基于 search_after 的游标分页搜索（更适合百万级深分页 / 无限滚动）。"""

    query_text = (q or "").strip()
    page_size = min(max(page_size, 1), 50)

    try:
        if not es.indices.exists(index=INDEX):
            return CursorSearchResponse(
                query=query_text,
                total=0,
                page_size=page_size,
                hits=[],
                ok=False,
                message=f"索引 {INDEX} 不存在，请运行 elasticsearch-quickstart/demo.py",
            )

        if query_text:
            must: list[dict] = [
                {
                    "multi_match": {
                        "query": query_text,
                        "fields": ["title^2", "content", "field_name"],
                        "type": "best_fields",
                    }
                }
            ]
        else:
            must = [{"match_all": {}}]

        filters: list[dict] = []
        if doc_type.strip():
            filters.append({"term": {"doc_type": doc_type.strip()}})

        body_query: dict = {"bool": {"must": must}}
        if filters:
            body_query["bool"]["filter"] = filters

        search_kwargs: dict = {
            "index": INDEX,
            "query": body_query,
            "size": page_size,
            # ES 8 禁止对 _id 做 fielddata 排序，用 keyword 字段 source_filename 作 tie-breaker
            "sort": [{"created_at": "desc"}, {"source_filename": "asc"}],
            "highlight": {
                "pre_tags": ["<mark>"],
                "post_tags": ["</mark>"],
                "fields": {
                    "title": {"number_of_fragments": 0},
                    "content": {"fragment_size": 120, "number_of_fragments": 1},
                    "field_name": {"number_of_fragments": 0},
                },
            },
        }

        # 将前端传来的 cursor 解析成 search_after
        if cursor:
            try:
                created_at_val, source_filename = cursor.split("|", 1)
                search_kwargs["search_after"] = [created_at_val, source_filename]
            except ValueError:
                # 光标解析失败，退化为从头查
                pass

        resp = es.search(**search_kwargs)

        total = resp["hits"]["total"]["value"]
        took_ms = int(resp.get("took", 0))

        hits: list[SearchHit] = []
        for hit in resp["hits"]["hits"]:
            src = hit["_source"]
            hl = hit.get("highlight", {})
            hits.append(
                SearchHit(
                    id=str(hit["_id"]),
                    score=float(hit.get("_score") or 0),
                    doc_type=str(src.get("doc_type", "")),
                    field_name=str(src.get("field_name", "")),
                    title=str(src.get("title", "")),
                    content=str(src.get("content", "")),
                    title_highlight=(hl.get("title") or [None])[0],
                    content_highlight=(hl.get("content") or [None])[0],
                    source_filename=str(src.get("source_filename", "")),
                    created_at=str(src.get("created_at", "")),
                )
            )

        next_cursor: str | None = None
        if resp["hits"]["hits"] and len(resp["hits"]["hits"]) == page_size:
            last = resp["hits"]["hits"][-1]
            sort_vals = last.get("sort") or []
            if len(sort_vals) >= 2:
                created_at_val = str(sort_vals[0])
                source_filename = str(sort_vals[1])
                next_cursor = f"{created_at_val}|{source_filename}"

        return CursorSearchResponse(
            query=query_text,
            total=total,
            page_size=page_size,
            hits=hits,
            next_cursor=next_cursor,
            took_ms=took_ms,
        )
    except Exception as exc:  # noqa: BLE001
        return CursorSearchResponse(
            query=query_text,
            total=0,
            page_size=page_size,
            hits=[],
            ok=False,
            message=str(exc),
        )


def get_document(doc_id: str) -> dict:
    """按 ES 文档 ID 获取单条原文，用于引用溯源。"""
    try:
        if not es.indices.exists(index=INDEX):
            return {
                "ok": False,
                "message": f"索引 {INDEX} 不存在",
            }
        resp = es.get(index=INDEX, id=doc_id)
        src = resp["_source"]
        hit = SearchHit(
            id=str(resp["_id"]),
            score=0.0,
            doc_type=str(src.get("doc_type", "")),
            field_name=str(src.get("field_name", "")),
            title=str(src.get("title", "")),
            content=str(src.get("content", "")),
            source_filename=str(src.get("source_filename", "")),
            created_at=str(src.get("created_at", "")),
        )
        return {"ok": True, "doc": hit.model_dump()}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "message": str(exc)}
