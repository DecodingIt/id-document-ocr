from services.paddle_service import PaddleOCRClient
from services.image_service import ImageProcessor
from config import ONNX_MODEL_PATH

ocr_client = PaddleOCRClient()

image_processor = ImageProcessor(model_path=ONNX_MODEL_PATH)

def get_ocr_client() -> PaddleOCRClient:
    return ocr_client

def get_image_processor() -> ImageProcessor:
    return image_processor
