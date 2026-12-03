from pathlib import Path
from threading import Lock
import cv2
import numpy as np
from paddleocr import PaddleOCR
from config import PADDLE_MODEL_PATH

class PaddleOCRClient:
    def __init__(self):
        root = Path(PADDLE_MODEL_PATH)
        for kind in ('det', 'rec', 'cls'):
            for name in ('inference.pdmodel', 'inference.pdiparams'):
                if not (root / kind / name).is_file():
                    raise RuntimeError('Local PaddleOCR models are missing.')
        self.lock = Lock()
        self.ocr = PaddleOCR(use_angle_cls=True, lang='ar', use_gpu=False, show_log=False,
                             det_model_dir=str(root/'det'), rec_model_dir=str(root/'rec'),
                             cls_model_dir=str(root/'cls'))

    def extract_text_sync(self, image):
        pixels = cv2.cvtColor(np.array(image.convert('RGB')), cv2.COLOR_RGB2BGR)
        with self.lock:
            result = self.ocr.ocr(pixels, cls=True)
        if not result or not result[0]:
            return ''
        return '\n'.join(line[1][0] for line in result[0] if line and len(line) > 1)
