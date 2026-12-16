from fastapi import FastAPI

from genesis import __version__

app = FastAPI(
    title="Genesis Local API",
    version=__version__,
    description="Local-only API foundation. Neural training is not enabled in this scaffold.",
)


@app.get("/health")
async def health() -> dict[str, str | bool]:
    return {
        "status": "ok",
        "project": "Genesis",
        "version": __version__,
        "training_enabled": False,
    }
