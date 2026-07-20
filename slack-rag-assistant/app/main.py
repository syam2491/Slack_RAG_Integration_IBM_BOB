# app/main.py
import asyncio
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from slack_bolt.adapter.fastapi.async_handler import AsyncSlackRequestHandler
from app.config import get_settings
from app.middleware.logging import RequestLoggingMiddleware, get_logger
from app.slack.events import create_slack_app
from app.slack.socket_mode import start_socket_mode
from app.rag.pipeline import initialize_rag
logger = get_logger(__name__)
settings = get_settings()
slack_app = create_slack_app()
slack_handler = AsyncSlackRequestHandler(slack_app)
@asynccontextmanager
async def lifespan(application: FastAPI):
    logger.info("=" * 50)
    logger.info("🚀 Slack RAG Assistant starting...")
    logger.info(f"   Environment : {settings.app_env}")
    logger.info(f"   Port        : {settings.app_port}")
    logger.info("=" * 50)
    # ── Check Slack tokens ────────────────────────────────────
    if not settings.slack_bot_token:
        logger.warning("⚠️  SLACK_BOT_TOKEN missing")
    else:
        logger.info("✅ SLACK_BOT_TOKEN loaded")
    if not settings.slack_signing_secret:
        logger.warning("⚠️  SLACK_SIGNING_SECRET missing")
    else:
        logger.info("✅ SLACK_SIGNING_SECRET loaded")
    if not settings.slack_app_token:
        logger.warning("⚠️  SLACK_APP_TOKEN missing")
    else:
        logger.info("✅ SLACK_APP_TOKEN loaded")
    # ── Check Groq key ────────────────────────────────────────
    if not settings.groq_api_key:
        logger.warning("⚠️  GROQ_API_KEY missing")
    else:
        logger.info("✅ GROQ_API_KEY loaded")
    # ── Initialize RAG pipeline ───────────────────────────────
    logger.info("🔄 Initializing RAG pipeline...")
    try:
        initialize_rag()
        logger.info("✅ RAG pipeline ready")
    except Exception as e:
        logger.error(f"❌ RAG initialization failed: {e}")
        logger.warning("⚠️  Server will start but RAG is not available")
    # ── Start Socket Mode ─────────────────────────────────────
    if settings.slack_app_token:
        logger.info("🔌 Launching Socket Mode...")
        asyncio.create_task(start_socket_mode())
        logger.info("✅ Socket Mode launched")
    else:
        logger.warning("⚠️  Socket Mode skipped — token missing")
    logger.info("✅ Server ready")
    yield
    logger.info("🛑 Shutting down...")
# ── Create FastAPI App ────────────────────────────────────────
app = FastAPI(
    title="Slack RAG Assistant",
    description="Enterprise AI-powered Slack bot using RAG",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if settings.app_env == "development" else None,
    redoc_url="/redoc" if settings.app_env == "development" else None,
)
app.add_middleware(RequestLoggingMiddleware)
# ── Endpoints ─────────────────────────────────────────────────
@app.get("/", tags=["System"])
async def root():
    return JSONResponse(
        status_code=200,
        content={
            "message": "Slack RAG Assistant is running.",
            "docs": "/docs",
            "health": "/health",
        },
    )
@app.get("/health", tags=["System"])
async def health_check():
    return JSONResponse(
        status_code=200,
        content={
            "status": "ok",
            "app": "Slack RAG Assistant",
            "version": "1.0.0",
            "environment": settings.app_env,
            "llm": "Groq llama-3.3-70b-versatile",
            "embeddings": "HuggingFace all-MiniLM-L6-v2",
            "vectordb": "FAISS",
        },
    )
@app.get("/slack/events", tags=["Slack"])
async def slack_events_get():
    return JSONResponse(
        status_code=200,
        content={"message": "Slack webhook active."},
    )
@app.post("/slack/events", tags=["Slack"])
async def slack_events_post(request: Request):
    return await slack_handler.handle(request)
@app.post("/rag/rebuild", tags=["RAG"])
async def rebuild_rag_endpoint():
    """Rebuild vectorstore after adding new documents."""
    try:
        from app.rag.pipeline import rebuild_rag
        rebuild_rag()
        return JSONResponse(
            status_code=200,
            content={"message": "RAG pipeline rebuilt successfully."},
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)},
        )
@app.get("/rag/status", tags=["RAG"])
async def rag_status():
    """Check RAG pipeline status."""
    from app.rag.pipeline import get_vectorstore
    vectorstore = get_vectorstore()
    return JSONResponse(
        status_code=200,
        content={
            "rag_ready": vectorstore is not None,
            "documents_path": settings.documents_path,
            "vectorstore_path": settings.vectorstore_path,
            "llm": "Groq llama-3.3-70b-versatile",
            "embeddings": "HuggingFace all-MiniLM-L6-v2",
        },
    )
if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=settings.app_port,
        reload=True,
        log_level=settings.log_level.lower(),
    )