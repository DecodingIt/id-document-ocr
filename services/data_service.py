import os
import csv
import re
import logging
from html.parser import HTMLParser
from threading import Lock
from config import CSV_LOG_FILE

logger = logging.getLogger(__name__)
csv_lock = Lock()


class HTMLStripper(HTMLParser):
    """Strip HTML tags from Chandra's structured output → plain text."""
    def __init__(self):
        super().__init__()
        self._parts: list[str] = []

    def handle_data(self, data: str):
        self._parts.append(data)

    def get_text(self) -> str:
        return "\n".join(p.strip() for p in self._parts if p.strip())


def parse_id_data(raw_text: str) -> dict:
    """
    Step 1 – Clean text.
    Step 2 – Extract ID fields using robust heuristics for PaddleOCR's LTR Arabic output.
    """
    logger.info(f"Plain text:\n{raw_text}")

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
        extracted["Date_of_Birth"] = m.group(1)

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


def save_to_csv(
    scan_id: str, timestamp: str, filename: str, data: dict
) -> str:
    """Append one extraction record to the CSV log (runs in a threadpool)."""
    try:
        with csv_lock:
            file_exists = os.path.isfile(CSV_LOG_FILE)
            with open(
                CSV_LOG_FILE, mode='a', newline='', encoding='utf-8-sig'
            ) as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow([
                        "Scan ID", "Timestamp", "Filename",
                        "National Number", "Gender", "Date of Birth",
                        "Place of Birth", "English Name", "Arabic Name",
                    ])
                writer.writerow([
                    scan_id, timestamp, filename,
                    data.get("National_Number", "N/A"),
                    data.get("Gender",          "N/A"),
                    data.get("Date_of_Birth",   "N/A"),
                    data.get("Place_of_Birth",  "N/A"),
                    data.get("English_Name",    "N/A"),
                    data.get("Arabic_Name",     "N/A"),
                ])
                f.flush()
                os.fsync(f.fileno())
        return "Success"
    except Exception as e:
        logger.error(f"CSV save failed: {e}")
        return f"FAILED: {e}"

def get_all_records() -> list:
    """Return all saved extraction records from the CSV log."""
    try:
        with csv_lock:
            if not os.path.isfile(CSV_LOG_FILE):
                return []
            with open(CSV_LOG_FILE, mode='r', encoding='utf-8-sig') as f:
                records = list(csv.DictReader(f))
        return records
    except Exception as e:
        logger.error(f"CSV read failed: {e}")
        raise
