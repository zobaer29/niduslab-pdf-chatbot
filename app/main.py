from contextlib import asynccontextmanager
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.services.answer_generator import AnswerGenerator


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    store_dir = os.getenv("VECTOR_STORE_DIR", "data/vector_store").strip() or "data/vector_store"
    app.state.store_dir = store_dir
    app.state.answer_generator = None
    app.state.init_error = ""

    try:
        app.state.answer_generator = AnswerGenerator(store_dir=store_dir)
    except Exception as exc:
        app.state.init_error = str(exc)

    yield


app = FastAPI(
    title="NidusLab PDF Chatbot",
    description="Grounded QA chatbot for Machine_Learning_Essentials.pdf",
    version="1.0.0",
    lifespan=lifespan,
)
if Path("data/figures").exists():
    app.mount("/figures", StaticFiles(directory="data/figures"), name="figures")
app.include_router(router)
