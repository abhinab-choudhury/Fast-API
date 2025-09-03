import uvicorn
from fastapi import FastAPI
from app.api import index_routes, audio_routes, audio_video_routes
from app.configs import settings

def create_app() -> FastAPI:
    app = FastAPI(title=settings.APP_NAME)

    app.include_router(index_routes.router)
    app.include_router(audio_routes.router)
    app.include_router(audio_video_routes.router)
    
    return app

app = create_app()

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )
