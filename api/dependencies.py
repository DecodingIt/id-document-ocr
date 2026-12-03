from functools import lru_cache
from config import ONNX_MODEL_PATH

@lru_cache(maxsize=1)
def get_ocr_client():
    from services.paddle_service import PaddleOCRClient
    return PaddleOCRClient()

@lru_cache(maxsize=1)
def get_image_processor():
    from services.image_service import ImageProcessor
    return ImageProcessor(model_path=ONNX_MODEL_PATH)
