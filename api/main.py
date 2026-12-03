import os
from fastapi import FastAPI
from api.routes import router
from api.security import RequestGuard

def create_app():
    key = os.getenv('ID_OCR_API_KEY', '')
    if len(key) < 32 or not key.isascii() or any(c.isspace() for c in key):
        raise RuntimeError('Set ID_OCR_API_KEY to a random ASCII key of at least 32 characters.')
    app = FastAPI(title='ID Scanner API', docs_url=None, redoc_url=None, openapi_url=None)
    app.include_router(router)
    app.add_middleware(RequestGuard, api_key=key)
    return app
