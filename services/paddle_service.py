import asyncio
import numpy as np
from typing import List
from PIL import Image
import cv2
from paddleocr import PaddleOCR

class PaddleOCRClient:
    """
    Client for extracting text from images using local PaddleOCR models.
    """

    def __init__(self):
        # In Docker (Linux), the native PaddlePaddle engine is rock-solid.
        self.ocr = PaddleOCR(use_angle_cls=True, lang='ar')

    def _extract_sync(self, img: Image.Image) -> str:
        """
        Synchronous OCR extraction wrapper.
        """
        # Convert PIL Image to OpenCV BGR format (PaddleOCR native format)
        img_np = np.array(img.convert('RGB'))
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        
        result = self.ocr.ocr(img_bgr)
        
        # PaddleOCR returns a list of results, one per input image.
        # Since we pass a single image, we look at result[0].
        if not result or not result[0]:
            return ""
            
        texts = []
        for line in result[0]:
            if line and len(line) > 1:
                # line format: [[points], (text, confidence)]
                texts.append(line[1][0])
                
        return "\n".join(texts)

    async def extract_text(
        self, images: List[Image.Image], system_prompt: str = ""
    ) -> List[str]:
        """
        Processes a batch of images with PaddleOCR.
        Returns a list of extracted text strings.
        (system_prompt is ignored, kept for compatibility with existing routes)
        """
        if not images:
            return []

        # Process the batch concurrently in a threadpool
        # so we don't block the FastAPI async event loop
        tasks = [asyncio.to_thread(self._extract_sync, img) for img in images]
        return await asyncio.gather(*tasks)
