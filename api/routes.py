import asyncio
import uuid
import warnings
from datetime import datetime, timezone
from io import BytesIO
from threading import Lock
from fastapi import APIRouter, File, UploadFile, HTTPException, Query
from PIL import Image, ImageOps
from api.dependencies import get_ocr_client, get_image_processor
from config import MAX_UPLOAD_BYTES, MAX_IMAGE_PIXELS, STORE_RECORDS
from services.data_service import parse_id_data, save_to_csv, get_all_records

router = APIRouter()
inference_lock = Lock()

def process_image_sync(file_bytes):
    with warnings.catch_warnings():
        warnings.simplefilter('error', Image.DecompressionBombWarning)
        with Image.open(BytesIO(file_bytes)) as image:
            if image.format not in {'JPEG', 'PNG'} or getattr(image, 'n_frames', 1) != 1:
                raise ValueError('Unsupported image.')
            width, height = image.size
            if min(width, height) < 32 or width * height > MAX_IMAGE_PIXELS:
                raise ValueError('Invalid image dimensions.')
            return ImageOps.exif_transpose(image).convert('RGB')

def run_pipeline(file_bytes):
    # Native inference retains this lock even when the client disconnects.
    if not inference_lock.acquire(blocking=False):
        raise HTTPException(503, 'OCR busy. Try again later.')
    try:
        try:
            image = process_image_sync(file_bytes)
        except Exception:
            raise HTTPException(400, 'Invalid image; use a single JPEG or PNG within the limits.') from None
        try:
            processed = get_image_processor().process(image, 15)
            raw_text = get_ocr_client().extract_text_sync(processed)
            if not raw_text.strip():
                raise HTTPException(422, 'No readable text found.')
            data = parse_id_data(raw_text)
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(503, 'Image processing unavailable or failed.') from None
        scan_id = str(uuid.uuid4())
        timestamp = datetime.now(timezone.utc).isoformat()
        filename = f'{scan_id}.image'
        status = 'Disabled'
        if STORE_RECORDS:
            try:
                status = save_to_csv(scan_id, timestamp, filename, data)
            except Exception:
                raise HTTPException(503, 'Record could not be saved.') from None
        return {'scan_id': scan_id, 'filename': filename, 'extracted_data': data,
                'timestamp': timestamp, 'csv_save_status': status}
    finally:
        inference_lock.release()

@router.post('/extract/')
async def extract_id(file: UploadFile = File(...)):
    try:
        if file.content_type not in {'image/jpeg', 'image/png'}:
            raise HTTPException(400, 'Use a JPEG or PNG image.')
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, 'Image too large.')
        return await asyncio.to_thread(run_pipeline, data)
    finally:
        await file.close()

@router.get('/records/')
def get_records(limit: int = Query(100, ge=1, le=100), offset: int = Query(0, ge=0)):
    if not STORE_RECORDS:
        raise HTTPException(404, 'Record storage is disabled.')
    try:
        return {'records': get_all_records(limit, offset)}
    except Exception:
        raise HTTPException(503, 'Records unavailable.') from None
