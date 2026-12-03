import csv
import os
import re
from datetime import datetime
from pathlib import Path
from threading import Lock
from config import CSV_LOG_FILE, MAX_RECORDS, MAX_CSV_BYTES
csv_lock = Lock()
FIELDS = ['Scan ID', 'Timestamp', 'Filename', 'National Number', 'Gender',
          'Date of Birth', 'Place of Birth', 'English Name', 'Arabic Name']
KEYS = ['National_Number', 'Gender', 'Date_of_Birth', 'Place_of_Birth',
        'English_Name', 'Arabic_Name']

def parse_id_data(raw_text: str) -> dict:
    """
    Step 1 – Clean text.
    Step 2 – Extract ID fields using robust heuristics for PaddleOCR's LTR Arabic output.
    """

    extracted: dict = {
        "National_Number": "N/A",
        "Gender":          "N/A",
        "Date_of_Birth":   "N/A",
        "Place_of_Birth":  "N/A",
        "English_Name":    "N/A",
        "Arabic_Name":     "N/A",
    }

    # 1. National Number — 10 digit number
    m = re.search(r'\b(\d{10})\b', raw_text)
    if m:
        extracted["National_Number"] = m.group(1)

    # 2. Gender — look for reversed "ذكر" (ركذ) or "انثى" (ىثنا)
    if 'ركذ' in raw_text:
        extracted["Gender"] = "ذكر (Male)"
    elif 'ىثنا' in raw_text or 'ىثنأ' in raw_text:
        extracted["Gender"] = "انثى (Female)"

    # 3. Date of Birth — look for DD/MM/YYYY even if OCR messed up slightly
    # e.g., 12/01/2000
    m = re.search(r'(\d{2}[/.\-]\d{2}[/.\-]\d{4})', raw_text)
    if m:
        try:
            datetime.strptime(re.sub(r"[.\-]", "/", m.group(1)), "%d/%m/%Y")
            extracted["Date_of_Birth"] = m.group(1)
        except ValueError:
            pass

    # 4. Place of Birth — look for reversed "الولادة" (ةدالولا)
    # Format usually: نامع:ةدالولا (Amman : Birthplace)
    m = re.search(r'([\u0600-\u06FF]+)\s*[:\-]?\s*ةدالولا', raw_text)
    if m:
        extracted["Place_of_Birth"] = m.group(1)[::-1] # Reverse it back to Arabic

    # 5. Arabic Name — look for reversed "الإسم" (مسإلا) or "الاسم" (مسالا)
    m = re.search(r'([\u0600-\u06FF\s]+)\s*[:\-]?\s*مسإلا', raw_text)
    if m:
        first_name = m.group(1).strip()[::-1]
        
        # Try to find the last name on the following lines by finding the line with مسإلا
        lines = raw_text.split('\n')
        full_name = first_name
        for i, line in enumerate(lines):
            if 'مسإلا' in line and i + 1 < len(lines):
                # Next line might be the middle/last name
                next_word = lines[i+1].strip()
                # If it's Arabic, reverse it
                if re.search(r'[\u0600-\u06FF]', next_word):
                    full_name += " " + next_word[::-1]
                break
        
        extracted["Arabic_Name"] = full_name

    return extracted


def safe_cell(value):
    value = str(value)
    if len(value) > 1024:
        raise ValueError('Record field too long.')
    if value.lstrip().startswith(('=', '+', '-', '@')) or value.startswith(('\t', '\r', '\n')):
        return "'" + value
    return value


def _read_rows():
    path = Path(CSV_LOG_FILE)
    if not path.exists():
        return []
    if path.stat().st_size > MAX_CSV_BYTES:
        raise ValueError('Record store is too large.')
    with path.open(newline='', encoding='utf-8-sig') as file:
        reader = csv.reader(file)
        if next(reader, None) != FIELDS:
            raise ValueError('Invalid record schema.')
        rows = []
        for row in reader:
            if len(row) != len(FIELDS) or len(rows) >= MAX_RECORDS:
                raise ValueError('Invalid or oversized record store.')
            rows.append(row)
    return rows


def save_to_csv(scan_id, timestamp, filename, data):
    # Single-process use only; deploy exactly one application worker.
    with csv_lock:
        rows = _read_rows()
        if len(rows) >= MAX_RECORDS:
            raise ValueError('Record capacity reached.')
        row = [safe_cell(v) for v in [scan_id, timestamp, filename] +
               [data.get(key, 'N/A') for key in KEYS]]
        path = Path(CSV_LOG_FILE)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        new = not path.exists()
        fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
        with os.fdopen(fd, 'a', newline='', encoding='utf-8-sig') as file:
            writer = csv.writer(file)
            if new:
                writer.writerow(FIELDS)
            writer.writerow(row)
            file.flush()
            os.fsync(file.fileno())
    return 'Success'


def get_all_records(limit=100, offset=0):
    if not 1 <= limit <= 100 or offset < 0:
        raise ValueError('Invalid pagination.')
    with csv_lock:
        return [dict(zip(FIELDS, row)) for row in _read_rows()[offset:offset+limit]]
