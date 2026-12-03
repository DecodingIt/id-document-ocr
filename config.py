import os
from pathlib import Path
OUTPUT_PATH = os.getenv('OUTPUT_PATH', './local-test-data')
CSV_LOG_FILE = str(Path(OUTPUT_PATH) / 'id_extractions_log.csv')
ONNX_MODEL_PATH = os.getenv('ONNX_MODEL_PATH', 'models/corner_detector.onnx')
PADDLE_MODEL_PATH = os.getenv('PADDLE_MODEL_PATH', 'models/paddle')
STORE_RECORDS = os.getenv('STORE_RECORDS', 'false').lower() == 'true'
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_BODY_BYTES = MAX_UPLOAD_BYTES + 64 * 1024
MAX_IMAGE_PIXELS = 12_000_000
MAX_RECORDS = 1000
MAX_CSV_BYTES = 10 * 1024 * 1024
