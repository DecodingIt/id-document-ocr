import os

# Output Data Path
OUTPUT_PATH = os.getenv("OUTPUT_PATH", "/app/data")
os.makedirs(OUTPUT_PATH, exist_ok=True)
CSV_LOG_FILE = os.path.join(OUTPUT_PATH, "id_extractions_log.csv")

# ONNX Model Settings
ONNX_MODEL_PATH = os.getenv("ONNX_MODEL_PATH", "models/corner_detector.onnx")
