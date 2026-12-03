# ID Document OCR

A Python API for extracting structured fields from ID-card images using ONNX-based corner detection, OpenCV perspective correction, and Arabic PaddleOCR.

This project is a prototype for local evaluation with synthetic documents. Extraction uses layout-specific heuristics, and results require human verification. It does not verify document authenticity or identity.

## Features

- Accepts one image per request through a FastAPI endpoint.
- Detects document corners and corrects perspective before recognition.
- Runs Arabic text recognition through PaddleOCR in the application process.
- Extracts a national number, gender, date of birth, birthplace, and Arabic name when the expected text patterns match.
- Returns JSON and appends extraction records to a local CSV file.
- Includes a Dockerfile and Docker Compose configuration.

No Gemini, Chandra, vLLM, or RunPod service is used by the current application. Some service names still reflect an older implementation.

## Architecture

```mermaid
flowchart LR
    A[Image upload] --> B[FastAPI]
    B --> C[Pillow RGB decoding]
    C --> D[ONNX corner detector]
    D --> E[OpenCV perspective correction]
    E --> F[Arabic PaddleOCR]
    F --> G[Heuristic field parsing]
    G --> H[JSON response]
    G --> I[Local CSV]
```

The image processor resizes and pads the image to a 224 × 224 model input, normalizes it, and maps predicted corner heatmaps back to the original image. It then applies a perspective transform with a target height of 1,024 pixels and 15 pixels of padding on each side. Output width depends on the predicted aspect ratio.

Image processing and OCR are dispatched to worker threads. OCR and ONNX objects are initialized during module import and shared across requests. CSV access uses a process-local threading lock; it is not coordinated across multiple server processes.

```text
api/
  main.py                 FastAPI application and CORS settings
  routes.py               Extraction and record retrieval endpoints
  dependencies.py         Shared OCR and image-processing objects
services/
  image_service.py        Corner inference and perspective correction
  paddle_service.py       PaddleOCR wrapper
  data_service.py         Field parsing and CSV persistence
models/
  corner_detector.onnx    Required corner-detection model
config.py                 Output and ONNX model paths
main.py                   Application entry point
requirements.txt          Python dependency declarations
setup_models.py           Separate Paddle model downloader; see limitations
Dockerfile
docker-compose.yml
```

## Setup for local evaluation

Python 3.11 is the version selected by the Dockerfile. Installation and end-to-end inference have not been independently verified for this snapshot. Native dependency and platform compatibility must be checked in your environment.

From the project root, create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install the declared dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

The dependency list pins `paddleocr==2.7.3`, constrains NumPy to `<2.0.0`, and otherwise largely uses minimum versions. There is no lockfile or verified compatibility matrix. The application directly uses FastAPI, Uvicorn, python-multipart, Pillow, NumPy, OpenCV, ONNX Runtime, and PaddleOCR/PaddlePaddle. `httpx`, `pypdfium2`, and `paddle2onnx` are declared but not directly imported by the current source.

### Models

Model binaries are intentionally excluded from this clean source distribution. For private local evaluation, supply your existing corner detector separately; confirm its provenance and redistribution terms before sharing it. Ensure `models/corner_detector.onnx` exists, or set `ONNX_MODEL_PATH` to an existing model file. No downloader or training procedure for this model is included. Its provenance and redistribution terms need to be documented.

The OCR wrapper constructs `PaddleOCR(use_angle_cls=True, lang='ar')` without explicit model directories. Initial startup may download PaddleOCR models and requires a writable cache. The application does not send images to a remote OCR API, but fully offline startup is not established.

`setup_models.py` downloads models into `models/paddle/`; the OCR wrapper does not reference those directories. The script also disables TLS certificate verification and has inadequate archive-extraction safeguards. It is not part of this setup procedure and should be corrected before use.

### Configuration

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `OUTPUT_PATH` | `/app/data` | CSV output directory, created at import time |
| `ONNX_MODEL_PATH` | `models/corner_detector.onnx` | Corner detector path, relative to the working directory unless absolute |

For local use, select an empty directory for synthetic test records. On PowerShell:

```powershell
$env:OUTPUT_PATH = Join-Path (Get-Location) 'local-test-data'
```

On Linux/macOS:

```bash
export OUTPUT_PATH="$PWD/local-test-data"
```

Environment variables must be set before starting the application. The code does not load a `.env` file. CORS origins are hardcoded in `api/main.py`.

Start a single worker bound to localhost:

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Interactive API documentation: <http://127.0.0.1:8000/docs>.

### Docker

The Dockerfile uses Python 3.11 and installs `libgl1`, `libglib2.0-0`, and `libgomp1`. For an isolated local evaluation with synthetic inputs:

```bash
docker build -t id-document-ocr .
docker volume create id-ocr-test-data
docker run --rm -p 127.0.0.1:8000:8000 -v id-ocr-test-data:/app/data id-document-ocr
```

This command uses a separate data volume. Model downloads may still occur when the container starts. The supplied Compose configuration instead mounts `./data`, publishes port 8000 without a localhost restriction, and provides a Hugging Face cache volume that the current application does not reference. Review that configuration before using it.

## API

### `POST /extract/`

Send an image as multipart form field `file`. Use synthetic test documents only:

```bash
curl -X POST http://127.0.0.1:8000/extract/ -F "file=@synthetic-id.png;type=image/png"
```

On Windows PowerShell, use `curl.exe` if `curl` resolves to a PowerShell alias.

Illustrative response shape; placeholders do not represent a measured OCR result:

```json
{
  "scan_id": "<generated UUID>",
  "filename": "synthetic-id.png",
  "extracted_data": {
    "National_Number": "N/A",
    "Gender": "N/A",
    "Date_of_Birth": "N/A",
    "Place_of_Birth": "N/A",
    "English_Name": "N/A",
    "Arabic_Name": "N/A"
  },
  "timestamp": "<server-local ISO timestamp without timezone offset>",
  "csv_save_status": "Success"
}
```

| Field | Current behavior |
| --- | --- |
| `National_Number` | First standalone sequence of 10 digits; no checksum or identity validation |
| `Gender` | Recognizes specific reversed Arabic tokens |
| `Date_of_Birth` | First `DD/MM/YYYY`, `DD-MM-YYYY`, or `DD.MM.YYYY`-shaped match; no calendar validation |
| `Place_of_Birth` | Matches a reversed Arabic birth-label pattern and reverses the captured token |
| `Arabic_Name` | Matches one reversed Arabic name-label spelling and may append the next Arabic line |
| `English_Name` | Always `N/A`; extraction is not implemented |

Unmatched fields use `N/A`. A successful HTTP response is not evidence that the image contains an ID or that its fields are correct. Empty recognized text can still produce a successful response with placeholders. CSV write failures are returned in `csv_save_status` and do not automatically change the HTTP success status.

Non-image content types and undecodable images normally return HTTP 400. Preprocessing, OCR, and parsing exceptions return HTTP 500. A missing multipart field is handled by FastAPI request validation. There is no PDF or batch-upload endpoint.

### `GET /records/`

Returns `{"records": [...]}` containing all rows read from the CSV. CSV field names contain spaces, such as `National Number`, unlike the extraction response's underscore-separated names. A missing CSV produces an empty list. There is no pagination, authentication, or per-user record filtering.

## Privacy and security limitations

Do not expose the current service publicly or use it with real identity documents without addressing these issues:

- Both endpoints are unauthenticated. CORS is not an authentication mechanism.
- Raw OCR text is logged at INFO level, and parsed identity fields and uploaded filenames are stored in plaintext CSV.
- No application-level upload-size limit, rate limit, retention policy, deletion endpoint, or bounded inference queue is implemented.
- Some error responses include internal exception details.
- Filenames are written to CSV without spreadsheet-formula neutralization.
- Shared OCR concurrency and multi-process CSV writes need explicit handling and testing.

The application does not explicitly save uploaded image bytes, but upload handling can use temporary storage. Do not treat it as a guaranteed memory-only processing system.

Before sharing source, remove real records, credentials, personal metadata, and unnecessary generated files from both the working tree and Git history. Ignore rules alone do not remove tracked or historical files.

## Validation and known limitations

The reviewed snapshot passed Python syntax parsing and isolated checks of the field parser using synthetic text. These checks confirmed placeholder behavior, absent English-name extraction, acceptance of invalid date-shaped strings, and dependence on reversed Arabic tokens. They did not validate OCR accuracy, corner-detection quality, deployment, dependency resolution, concurrency, or performance.

No automated test suite or accuracy benchmark is included. Corner predictions lack confidence and geometry validation, which can produce failed or oversized perspective transforms. The parser is tied to specific output patterns and is not a general multilingual ID parser. Outdated documentation for the former remote VLM architecture is excluded from this clean distribution.

## License and model provenance

No project license file was found in the reviewed snapshot. Source-code licensing and the provenance and redistribution terms of model files must be established before distribution. Third-party dependencies and model assets retain their respective terms.
