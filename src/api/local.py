"""Loopback release application: existing API plus the built React assets."""
from pathlib import Path
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse,JSONResponse
from fastapi.staticfiles import StaticFiles
from .main import create_app

ROOT=Path(__file__).resolve().parents[2]
def create_local_app(dist=None):
    dist=Path(dist) if dist else ROOT/'frontend/dist'
    app=FastAPI(title='Local manufacturing operations')
    app.mount('/api',create_app())
    if (dist/'assets').is_dir():app.mount('/assets',StaticFiles(directory=dist/'assets'),name='assets')
    @app.get('/icon.svg')
    def icon():
        if not (dist/'icon.svg').is_file():raise HTTPException(404,'Icon unavailable')
        return FileResponse(dist/'icon.svg',media_type='image/svg+xml')
    @app.get('/{path:path}')
    def frontend(path:str):
        if path not in ('','mission','planning','evaluation','diagnostics'):raise HTTPException(404,'Unknown local workspace')
        if not (dist/'index.html').is_file():return JSONResponse(status_code=503,content={'detail':'Frontend build unavailable. Run npm ci and npm run build in frontend, then restart.'})
        return FileResponse(dist/'index.html',headers={'Cache-Control':'no-cache'})
    return app
app=create_local_app()
