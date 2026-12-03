# ID Document OCR

A Python API that aligns ID-card images with an ONNX corner detector and OpenCV, recognizes Arabic text with local PaddleOCR, and returns structured fields.

This is a prototype for private evaluation using synthetic documents. Security regression tests pass, but full model inference, accuracy, dependency resolution for the OCR stack, and container deployment still require validation. It does not authenticate documents or verify identities.

## Processing pipeline

```mermaid
flowchart LR
    A[Authenticated image upload] --> B[Size and image validation]
    B --> C[ONNX corner detector]
    C --> D[OpenCV perspective correction]
    D --> E[Local Arabic PaddleOCR]
    E --> F[Heuristic field parsing]
    F --> G[JSON response]
    F -. Optional .-> H[Local CSV]
```

- One JPEG or PNG per request; other formats and multi-frame images are rejected.
- Model input is resized and padded to 224 × 224 pixels.
- Predicted corners are checked for bounds, convexity, minimum area and edge lengths.
- Perspective correction uses a 1,024-pixel document height with 15-pixel padding. The aspect ratio is bounded between 0.25 and 4.
- Arabic PaddleOCR uses explicit local model directories and CPU inference.
- A single inference lock serializes model initialization and processing, including when a client disconnects during native inference.
- CSV persistence is disabled by default. No remote Gemini, vLLM, Chandra or RunPod service is used.

## Project structure

```text
api/main.py                 Application factory; requires a private API key
api/security.py             Authentication and request limits before upload parsing
api/routes.py               Image validation, extraction and record endpoints
api/dependencies.py         Lazy, cached model initialization
services/image_service.py   ONNX inference and bounded perspective correction
services/paddle_service.py  Local PaddleOCR wrapper
services/data_service.py    Field parsing and optional CSV storage
config.py                   Configuration and resource limits
main.py                     Application entry point
setup_models.py             Checksum-required model download helper
tests/test_security.py      Synthetic security regression tests
requirements.txt            Application dependencies
requirements-test.txt       Lightweight test dependencies
Dockerfile
docker-compose.yml
```

Model binaries, identity records, credentials, generated caches and prior Git history are excluded from this source distribution. No license file or independently verified corner-model provenance has been supplied; establish redistribution permissions before sharing models or assigning a project license.

## Local setup

Use Python 3.11, matching the Dockerfile. Run commands from the project root.

Create and activate a virtual environment on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

On Linux/macOS, activate it with `source .venv/bin/activate` instead.

The OCR stack retains `paddleocr==2.7.3`, constrains PaddlePaddle to `>=2.6.1,<3.0`, NumPy to `>=1.26,<2.0`, and headless OpenCV to `>=4.8,<4.12`. These constraints reduce unintended major-version changes; they are not a validated full dependency lockfile or vulnerability clearance. Installation of the complete OCR stack has not been tested for this revision.

### Supply local models

For private evaluation, copy your existing model files into this structure without uploading them to GitHub:

```text
models/
  corner_detector.onnx
  paddle/
    det/inference.pdmodel
    det/inference.pdiparams
    rec/inference.pdmodel
    rec/inference.pdiparams
    cls/inference.pdmodel
    cls/inference.pdiparams
```

Each Paddle directory may also contain `inference.pdiparams.info`. Missing model files cause extraction to fail with a generic HTTP 503; they are not downloaded automatically by application code. Compatibility and fully offline inference must still be verified with the actual model files and installed Paddle libraries.

The optional downloader requires a trusted SHA-256 digest for **each source archive**:

```text
python setup_models.py --det-sha256 <trusted-detection-archive-digest> --rec-sha256 <trusted-recognition-archive-digest> --cls-sha256 <trusted-classifier-archive-digest>
```

The values above are placeholders, not runnable checksums. No independently verified vendor checksums are bundled. Obtain them through a trusted channel; hashing an untrusted download and accepting that hash does not establish authenticity. Existing model directories are never overwritten by the helper. It uses certificate-verified HTTPS, refuses redirects, bounds download size/time, verifies the digest, and copies only expected regular model files from a validated archive. It does not use general-purpose `extractall`.

### Set a private key and start

Generate a fresh key in your PowerShell session without printing it:

```powershell
$env:ID_OCR_API_KEY = python -c "import secrets; print(secrets.token_urlsafe(32))"
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

Linux/macOS equivalent:

```bash
export ID_OCR_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

Keep the key private. Do not commit it, put it in a URL, or share screenshots containing it. Restarting with a different key invalidates the previous key. Clients must send `Authorization: Bearer <key>`. Startup refuses a missing, short, whitespace-containing or non-ASCII key. Interactive documentation and OpenAPI endpoints are disabled, and CORS is not enabled. A browser frontend needs a separately reviewed same-origin/proxy integration.

### Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `ID_OCR_API_KEY` | Required | Random private key, at least 32 ASCII characters with no whitespace |
| `STORE_RECORDS` | `false` | Set exactly `true` (case-insensitive) to enable CSV writes and record retrieval |
| `OUTPUT_PATH` | `./local-test-data` | Output directory for optional records; Docker defaults to `/app/data` |
| `ONNX_MODEL_PATH` | `models/corner_detector.onnx` | Existing corner detector |
| `PADDLE_MODEL_PATH` | `models/paddle` | Existing `det`, `rec` and `cls` directories |

Set variables before startup. The Python application does not load `.env` files. Relative paths resolve from the working directory. Use exactly one application worker when persistence is enabled; CSV locks do not coordinate multiple processes.

### Docker

Supply the model directory and export `ID_OCR_API_KEY` as above, then:

```bash
docker compose up --build
```

Compose binds to localhost, disables record storage, mounts models read-only, uses a non-root user and a read-only filesystem, drops capabilities, and provides a bounded temporary filesystem. Model binaries are excluded from the build context. This configuration has been reviewed but not built or run in this environment. Native OCR libraries may need additional writable cache locations; verify them explicitly before deployment.

## API

All HTTP routes require the private key. The key grants access to the whole service; this is a single-operator design, not multi-user authorization.

### `POST /extract/`

Send multipart form field `file` with content type `image/png` or `image/jpeg`. PowerShell example, using a synthetic document you created:

```powershell
curl.exe -H "Authorization: Bearer $env:ID_OCR_API_KEY" -F "file=@synthetic-id.png;type=image/png" http://127.0.0.1:8000/extract/
```

The response contains:

| Key | Meaning |
| --- | --- |
| `scan_id` | Generated UUID |
| `filename` | Generated `<UUID>.image` label; original uploaded filename is discarded |
| `timestamp` | UTC ISO timestamp with offset |
| `extracted_data` | Parsed fields listed below |
| `csv_save_status` | `Disabled` by default, or `Success` when storage is explicitly enabled |

Extracted fields:

| Field | Current behavior |
| --- | --- |
| `National_Number` | First standalone ten-digit sequence; no checksum or identity validation |
| `Gender` | Specific reversed Arabic male/female tokens |
| `Date_of_Birth` | First date-shaped match, validated as a calendar date; original separator retained |
| `Place_of_Birth` | Reversed Arabic label pattern and captured birthplace token |
| `Arabic_Name` | Reversed Arabic name-label pattern, optionally followed by another Arabic line |
| `English_Name` | Always `N/A`; not implemented |

Unmatched fields are `N/A`. A successful response does not establish that the image contains an ID or that its fields are correct. Calendar validation does not validate age, a future date or the meaning of the matched date.

### `GET /records/?limit=100&offset=0`

Returns `{"records": [...]}` only when `STORE_RECORDS=true`. The maximum page size is 100; stored CSV keys use spaces, for example `National Number`. A missing CSV produces an empty list. Malformed headers/rows, oversized storage, and read failures produce a generic HTTP 503 without returning file contents or internal errors.

### Limits and status codes

- Image file: at most 8 MiB; total HTTP body: at most 8 MiB + 64 KiB.
- Image dimensions: at least 32 pixels per side and at most 12 million pixels in total.
- Body receipt: 30-second deadline; at most two admitted authenticated HTTP requests per process.
- Inference: one active request per process; busy calls receive HTTP 503 instead of accumulating an inference queue.
- Optional CSV: at most 1,000 records, maximum 1,024 characters per cell, and reads refused above 10 MiB. No automatic retention or deletion is implemented.
- HTTP 401: absent/invalid key; 400: invalid image/request; 408: body timeout; 413: size limit; 422: no readable text or request validation failure; 503: busy, processing failure or storage failure; 404: disabled record endpoint.

Responses use `Cache-Control: no-store`. Public errors do not include underlying exception strings. OCR text is not logged by application code, PaddleOCR logging is disabled, and original uploaded filenames are not persisted. Optional CSV values are neutralized for common spreadsheet-formula prefixes. None of these controls prevents an authorized client from deliberately exporting returned data.

## Tests and verification

Use a separate test environment to avoid altering an OCR installation:

```powershell
python -m venv .test-venv
.\.test-venv\Scripts\python -m pip install -r requirements-test.txt
.\.test-venv\Scripts\python -m pytest tests -q
```

The revision passed **43 synthetic tests** on Python 3.11.9. They cover authentication, disabled storage, body and image limits, disguised image formats, redacted errors, cancelled-request serialization, CSV schema/formula handling, date validation, archive path/link/size attacks, checksum enforcement, verified TLS configuration and actual OpenCV perspective transforms with substituted corner predictions. The isolated test environment passed `pip check`.

Tests substitute OCR and ONNX inference and mock downloader network responses. They do **not** establish OCR accuracy, model compatibility, live vendor availability, full dependency security, browser integration, Docker functionality, throughput, or public deployment readiness. The test runner emitted one upstream warning about its HTTP client integration.

## Deployment and privacy boundaries

Keep this service private while validating it. A public deployment still needs HTTPS, gateway request/rate limits, process-level memory/CPU limits and timeouts, monitoring without personal payloads, and an operational access/retention policy. The application cannot forcibly terminate a stuck native inference thread. An authenticated slow upload is bounded, but application controls do not replace network-level protections.

CSV storage, if enabled, remains plaintext and accessible to anyone with the service key or filesystem permissions. Unix-style restrictive creation permissions are used; Windows access permissions must be configured separately. Upload parsing may spool to temporary disk. Third-party libraries, reverse proxies, crash dumps and system backups require their own privacy review.

The parser remains layout-specific and discards OCR confidence information. No benchmark or guarantee of extraction quality is provided. Keep real ID records, keys and model files out of both source uploads and Git history.

The archive handling follows the risk categories in [Python's tarfile security guidance](https://docs.python.org/3/library/tarfile.html#extraction-filters); authentication comparisons use the constant-time comparison approach described in [FastAPI's security documentation](https://fastapi.tiangolo.com/advanced/security/http-basic-auth/). This project uses bearer keys, not HTTP Basic authentication.
