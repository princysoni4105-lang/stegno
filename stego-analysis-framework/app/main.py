"""FastAPI main application entrypoint."""
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure all working directories exist on startup
    for dir_path in [
        "uploads",
        "extracted",
        "results/reports",
        "results/figures",
        "results/metrics",
        "results/bitplanes",
        "ml/checkpoints",
        "dataset/cover",
        "dataset/lsb",
        "dataset/pvd",
        "dataset/dct",
        "dataset/fft",
        "static/css",
        "static/js",
        "templates",
    ]:
        os.makedirs(dir_path, exist_ok=True)
    yield


app = FastAPI(
    title="Hybrid Image Steganalysis and Hidden Data Extraction Framework",
    description="Cybersecurity research framework for digital steganography detection, bit-plane decomposition, deep learning fusion, and forensic payload recovery.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static and generated artifact directories
for route_prefix, dir_path in [
    ("/static", "static"),
    ("/results", "results"),
    ("/uploads", "uploads"),
    ("/extracted", "extracted"),
]:
    os.makedirs(dir_path, exist_ok=True)
    app.mount(route_prefix, StaticFiles(directory=dir_path), name=dir_path)

# Register routes
app.include_router(router)


@app.get("/")
def read_root():
    template_path = "templates/index.html"
    if os.path.exists(template_path):
        return FileResponse(template_path)
    return {
        "message": "Hybrid Image Steganalysis Framework Backend Running.",
        "documentation": "/docs",
        "health": "/health",
        "analyze": "POST /analyze"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
