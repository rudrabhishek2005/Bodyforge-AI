"""FastAPI application entrypoint for Body Forge AI."""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

# Ensure backend root is importable when running `uvicorn app.main:app`
BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.routes.api import router
from app.services.model_service import model_service
from app.utils.config import settings

logging.basicConfig(level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO))
logger = logging.getLogger("bodyforge")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Loading Body Forge models from %s ...", settings.model_dir_path)
    model_service.load()
    logger.info("Models loaded: %s", model_service.models_loaded)
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Multi-Exercise Assessment Based on Human Pose Estimation and Extended Relative Phase "
        "(Bodyweight Squat, Push-Up, Standing Alternating Dumbbell Biceps Curl)."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

cors_origins = settings.cors_origins_list
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials="*" not in cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(_request: Request, exc: Exception):
    logger.exception("Unhandled exception: %s", exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


app.include_router(router)

# Serve generated evaluation & EDA plots if present
plots_dir = settings.model_dir_path / "plots"
plots_dir.mkdir(parents=True, exist_ok=True)
app.mount("/plots", StaticFiles(directory=str(plots_dir)), name="plots")
