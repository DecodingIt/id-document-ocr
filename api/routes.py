import uuid
import asyncio
import logging
from io import BytesIO
from datetime import datetime

from fastapi import APIRouter, File, UploadFile, HTTPException, Depends
from PIL import Image

from api.dependencies import get_ocr_client, get_image_processor, PaddleOCRClient, ImageProcessor
from services.data_service import parse_id_data, save_to_csv, get_all_records

logger = logging.getLogger(__name__)

router = APIRouter()

def process_image_sync(file_bytes: bytes) -> Image.Image:
    """Open image bytes → PIL RGB image (runs in a threadpool)."""
    return Image.open(BytesIO(file_bytes)).convert("RGB")

@router.post("/extract/")
async def extract_id(
    file: UploadFile = File(...),
    ocr_client: PaddleOCRClient = Depends(get_ocr_client),
    image_processor: ImageProcessor = Depends(get_image_processor)
):
    """Receive an ID card image, process with ONNX, run OCR, and return structured data."""
    if not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400, detail="Must upload an image file."
        )

    file_bytes = await file.read()
    try:
        raw_image = await asyncio.to_thread(process_image_sync, file_bytes)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    # 1. Localization & Alignment (ONNX + OpenCV)
    try:
        processed_image = await asyncio.to_thread(image_processor.process, raw_image, 15)
    except Exception as e:
        logger.error(f"Image preprocessing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Image preprocessing failed: {e}")

    # 2. OCR Extraction (PaddleOCR)
    try:
        results = await ocr_client.extract_text([processed_image])
        if not results:
            raise ValueError("No results returned from model")
        raw_text = results[0]
    except Exception as e:
        logger.error(f"OCR extraction failed: {e}")
        raise HTTPException(status_code=500, detail=f"OCR extraction failed: {e}")

    # 3. Data Parsing & Cleanup
    try:
        extracted_data = parse_id_data(raw_text)
    except Exception as e:
        logger.error(f"Data parsing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Data parsing failed: {e}")

    # 4. Save to DB/CSV
    scan_id = str(uuid.uuid4())
    current_time = datetime.now().isoformat()
    save_status = await asyncio.to_thread(
        save_to_csv, scan_id, current_time, file.filename, extracted_data
    )

    return {
        "scan_id":        scan_id,
        "filename":       file.filename,
        "extracted_data": extracted_data,
        "timestamp":      current_time,
        "csv_save_status": save_status,
    }


@router.get("/records/")
def get_records():
    """Return all saved extraction records from the CSV log."""
    try:
        records = get_all_records()
        return {"records": records}
    except Exception as e:
        raise HTTPException(
            status_code=500, detail="Failed to retrieve records."
        )
