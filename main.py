"""Enterprise RAG + Agent – FastAPI backend"""
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, SecretStr
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from llm_client import LLMClient, ModelError, model_config, use_llm, iter_with_llm
from embedding_client import (ConfiguredEmbeddings, embedding_config, fingerprint,
                              list_embedding_models, space_path)

from rag_engine import (LLM_MODEL, TOP_K, SUPPORTED_EXTENSIONS, OCR_ENABLED, get_engine,
                        CHROMA_PATH, EMBED_MODEL, OLLAMA_URL)
from agent_engine import AgentEngine

app = FastAPI(title="Enterprise RAG")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 最多同时处理 2 个文件的向量化（含 OCR），防止多批次并发时内存爆炸
# _upload_sem = asyncio.Semaphore(2)
_upload_sem = asyncio.Semaphore(4)
_embedding_settings_lock = asyncio.Lock()

# ─── 文档上传 ──────────────────────────────────────────────────────────────────

@app.get("/api/ocr-status")
async def ocr_status():
    """返回服务端 OCR 的可用状态（依赖是否安装 + 环境变量开关）。"""
    available = False
    reason = ""
    if OCR_ENABLED:
        try:
            import os
            import pytesseract
            import pdf2image  # noqa: F401
            from rag_engine import _WIN_TESSERACT
            if sys.platform =="win32":
                from pathlib import Path
                tess = Path(_WIN_TESSERACT)
                if not tess.exists():
                    raise FileNotFoundError(
                        f"Tesseract未找到：{_WIN_TESSERACT}\n"
                        "请安装后设置环境变量 TESSERACT_PATH"
                    )
            pytesseract.pytesseract.tesseract_cmd = str(tess)
            pytesseract.get_languages()
            available = True
        except Exception as e:
            reason = str(e)
    else:
        reason = "OCR_ENABLED 环境变量未设为 true"
    return {"server_ocr_enabled": OCR_ENABLED, "available": available, "reason": reason}


@app.post("/api/upload")
async def upload(
    files: list[UploadFile] = File(...),
    paths: Optional[str] = Form(None),
    ocr: Optional[str] = Form(None),
):
    """
    用 run_in_threadpool 将阻塞的 add_document 移出事件循环，
    避免上传大量文件时 UI 长时间无响应。
    paths 字段：JSON 数组，与 files 一一对应，存放完整相对路径。
    ocr 字段：'true'/'false'，覆盖服务端 OCR_ENABLED 设置。
    """
    ocr_flag: Optional[bool] = None
    if ocr is not None:
        ocr_flag = ocr.lower() == "true"
    print(f"[Upload] 收到OCR参数: ocr={ocr}, ocr_flag={ocr_flag}")
    try:
        path_list: list[str] = json.loads(paths) if paths else []
        engine = get_engine()
        results = []
        for i, f in enumerate(files):
            filename = path_list[i] if i < len(path_list) else f.filename
            ext = Path(filename).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                results.append({
                    "filename": filename,
                    "status":   "error",
                    "detail":   f"不支持的文件类型 {ext}",
                })
                continue
            content = await f.read()
            try:
                async with _upload_sem:
                    info = await run_in_threadpool(
                        engine.add_document, filename, content, ocr_flag
                    )
                status = "duplicate" if info.get("duplicate") else "success"
                results.append({"status": status, **info})
            except Exception as e:
                print(f"[Upload Error] {filename}: {e}")
                import traceback
                traceback.print_exc()
                results.append({
                    "filename": filename,
                    "status":   "error",
                    "detail":   str(e),
                })
        return {"results": results}
    except Exception as e:
        print(f"[Upload Critical Error]: {e}")
        import traceback
        traceback.print_exc()
        # 确保返回JSON格式的错误
        return {
            "results": [{
                "filename": files[0].filename if files else "unknown",
                "status": "error",
                "detail": f"服务器内部错误: {str(e)}"
            }]
        }


# ─── 文档管理 ──────────────────────────────────────────────────────────────────

@app.get("/api/documents")
async def list_docs():
    return {"documents": get_engine().list_documents()}


@app.delete("/api/documents")
async def delete_all_docs():
    engine = get_engine()
    docs = engine.list_documents()
    deleted = []
    for doc in docs:
        try:
            await run_in_threadpool(engine.delete_document, doc["doc_id"])
            deleted.append(doc["doc_id"])
        except Exception:
            pass
    return {"status": "deleted", "count": len(deleted)}


@app.delete("/api/documents/{doc_id}")
async def delete_doc(doc_id: str):
    try:
        await run_in_threadpool(get_engine().delete_document, doc_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"status": "deleted", "doc_id": doc_id}


# ─── 对话 ─────────────────────────────────────────────────────────────────────

class HistoryTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    query: str
    provider: Optional[str] = None
    model: Optional[str] = None
    top_k: Optional[int] = None
    history: Optional[list[HistoryTurn]] = None


@app.post("/api/chat")
async def chat(req: ChatRequest):
    try:
        llm = LLMClient(model_config.snapshot(req.provider, req.model))
    except ModelError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    engine = get_engine()
    model = llm.config["model"]
    top_k   = req.top_k or TOP_K
    history = [{"role": t.role, "content": t.content} for t in (req.history or [])]

    with use_llm(llm):
        if history:
            search_query = await run_in_threadpool(
                engine.build_contextual_query, req.query, history
            )
            chunks = await run_in_threadpool(engine.search, search_query, top_k, True)
        else:
            chunks = await run_in_threadpool(engine.search, req.query, top_k, False)

    def stream():
        yield f"data: {json.dumps({'type': 'sources', 'sources': chunks})}\n\n"
        try:
            for token in iter_with_llm(llm, engine.stream_answer(req.query, chunks, model, history)):
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
        except ModelError as exc:
            yield f"data: {json.dumps({'type': 'error', 'content': str(exc)})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


# ─── 模型列表 ──────────────────────────────────────────────────────────────────

class ModelConfigRequest(BaseModel):
    provider: str
    base_url: str
    model: Optional[str] = None
    api_key: Optional[SecretStr] = None
    clear_api_key: bool = False
    activate: bool = False


@app.middleware("http")
async def protect_model_settings(request: Request, call_next):
    # Block browser pages on other origins from reading/changing model settings.
    if request.url.path in {"/api/model-config", "/api/models", "/api/model-test",
                            "/api/embedding-config", "/api/embedding-models", "/api/embedding-test"}:
        origin = request.headers.get("origin")
        if origin and origin != f"{request.url.scheme}://{request.headers.get('host')}":
            return JSONResponse({"detail": "模型设置仅允许同源访问。"}, status_code=403)
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    if request.url.path in {"/api/model-config", "/api/embedding-config"}:
        # Pydantic's default validation output may echo submitted credentials.
        return JSONResponse({"detail": "模型配置格式不正确，请检查各字段。"}, status_code=422)
    from fastapi.exception_handlers import request_validation_exception_handler
    return await request_validation_exception_handler(request, exc)


@app.exception_handler(ModelError)
async def safe_model_error(request: Request, exc: ModelError):
    return JSONResponse({"detail": str(exc)}, status_code=400)


@app.get("/api/model-config")
async def read_model_config():
    return model_config.public()


@app.put("/api/model-config")
async def save_model_config(req: ModelConfigRequest):
    try:
        return await run_in_threadpool(
            model_config.update, req.provider, req.base_url, req.model,
            req.api_key.get_secret_value() if req.api_key is not None else None,
            req.clear_api_key, req.activate,
        )
    except ModelError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/models")
async def list_models(provider: Optional[str] = None):
    try:
        config = model_config.snapshot(provider, require_model=False)
        models = await run_in_threadpool(LLMClient(config).list_models)
        return {"models": models, "default": config["model"], "provider": config["provider"]}
    except ModelError as exc:
        # Keep the legacy local fallback, but do not pretend an API lookup succeeded.
        if (provider or model_config.public()["provider"]) == "ollama":
            config = model_config.snapshot("ollama", require_model=False)
            return {"models": [config["model"]] if config["model"] else [],
                    "default": config["model"], "provider": "ollama", "warning": str(exc)}
        raise HTTPException(status_code=400, detail=str(exc))


class ModelTestRequest(BaseModel):
    provider: Optional[str] = None
    model: Optional[str] = None


@app.post("/api/model-test")
async def test_model(req: ModelTestRequest):
    try:
        client = LLMClient(model_config.snapshot(req.provider, req.model))
        await run_in_threadpool(client.chat, [{"role": "user", "content": "请只回复 OK"}])
        return {"ok": True, "provider": client.config["provider"], "model": client.config["model"]}
    except ModelError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def embedding_public():
    result = embedding_config.public()
    config = embedding_config.snapshot(require_key=False)
    result["space_id"] = fingerprint(config)
    return result


def probe_embedding(config):
    folder = space_path(config, CHROMA_PATH, EMBED_MODEL, OLLAMA_URL)
    adapter = ConfiguredEmbeddings(config, folder)
    try:
        adapter.embed_query("文档向量接口连接测试")
        return adapter.dimensions
    except ModelError:
        raise
    except Exception:
        raise ModelError("本地向量服务测试失败，请检查 Ollama 服务地址和向量模型是否已下载。") from None
    finally:
        adapter.close()


@app.get("/api/embedding-config")
async def read_embedding_config():
    return embedding_public()


@app.put("/api/embedding-config")
async def save_embedding_config(req: ModelConfigRequest):
    args = (req.provider, req.base_url, req.model,
            req.api_key.get_secret_value() if req.api_key is not None else None,
            req.clear_api_key, req.activate)
    async with _embedding_settings_lock:
        # Verify the actual vector endpoint before changing the active namespace.
        if req.activate:
            candidate = embedding_config.preview(*args)
            await run_in_threadpool(probe_embedding, candidate)
        await run_in_threadpool(embedding_config.update, *args)
        return embedding_public()


@app.get("/api/embedding-models")
async def embedding_models(provider: Optional[str] = None):
    config = embedding_config.snapshot(provider, require_model=False)
    models = await run_in_threadpool(list_embedding_models, config)
    return {"models": models, "default": config["model"], "provider": config["provider"]}


@app.post("/api/embedding-test")
async def embedding_test(req: ModelTestRequest):
    config = embedding_config.snapshot(req.provider, req.model)
    dimensions = await run_in_threadpool(probe_embedding, config)
    return {"ok": True, "provider": config["provider"], "model": config["model"],
            "dimensions": dimensions}


# ─── Agent 对话 ───────────────────────────────────────────────────────────────

@app.post("/api/agent/chat")
async def agent_chat(req: ChatRequest):
    try:
        llm = LLMClient(model_config.snapshot(req.provider, req.model))
    except ModelError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    agent = AgentEngine(get_engine())
    history = [{"role": t.role, "content": t.content} for t in (req.history or [])]

    def stream():
        try:
            for event in iter_with_llm(llm, agent.stream_agent(req.query, history)):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except ModelError as exc:
            yield f"data: {json.dumps({'type': 'error', 'content': str(exc)}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


# ─── 静态文件 ──────────────────────────────────────────────────────────────────

static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/")
async def index():
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
