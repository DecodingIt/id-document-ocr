import asyncio
import hashlib
import io
import logging
import sys
import tarfile
import types
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.main import create_app
from api import routes
from api.security import RequestGuard
from services import data_service as storage
import setup_models as models


@pytest.fixture
def client(monkeypatch, tmp_path):
    # Ephemeral test-only key; never a deployment credential.
    import secrets
    key = secrets.token_urlsafe(32)
    monkeypatch.setenv('ID_OCR_API_KEY', key)
    monkeypatch.setattr(routes, 'STORE_RECORDS', False)
    monkeypatch.setattr(storage, 'CSV_LOG_FILE', str(tmp_path/'records.csv'))
    with TestClient(create_app()) as client:
        client.headers['Authorization'] = 'Bearer ' + key
        yield client


@pytest.fixture
def png():
    output = io.BytesIO()
    Image.new('RGB', (64, 64), 'white').save(output, format='PNG')
    return output.getvalue()


@pytest.fixture
def fake_ocr(monkeypatch):
    processor = types.SimpleNamespace(process=lambda image, padding: image)
    engine = types.SimpleNamespace(extract_text_sync=lambda image: '0000000000\n29/02/2000')
    monkeypatch.setattr(routes, 'get_image_processor', lambda: processor)
    monkeypatch.setattr(routes, 'get_ocr_client', lambda: engine)
    return engine


@pytest.mark.parametrize('key', ['', 'short', ' ' * 40, '\u00e9' * 40])
def test_missing_or_invalid_key_fails_closed(monkeypatch, key):
    monkeypatch.setenv('ID_OCR_API_KEY', key)
    with pytest.raises(RuntimeError):
        create_app()


@pytest.mark.parametrize('path', ['/extract/', '/records/', '/docs', '/openapi.json'])
def test_unauthorized_before_processing(client, monkeypatch, path):
    sentinel = Mock(side_effect=AssertionError('Model loaded before auth'))
    monkeypatch.setattr(routes, 'get_image_processor', sentinel)
    client.headers.pop('Authorization')
    response = client.post(path, content=b'invalid multipart') if path == '/extract/' else client.get(path)
    assert response.status_code == 401
    assert response.headers['cache-control'] == 'no-store'
    sentinel.assert_not_called()


def test_wrong_key(client):
    assert client.get('/records/', headers={'Authorization': 'Bearer wrong'}).status_code == 401


def test_storage_disabled(client):
    assert client.get('/records/').status_code == 404


def test_synthetic_extraction_no_persistence_or_filename_leak(client, png, fake_ocr, caplog):
    with caplog.at_level(logging.INFO):
        result = client.post('/extract/', files={'file': ('=SENSITIVE_NAME.png', png, 'image/png')})
    assert result.status_code == 200
    data = result.json()
    assert data['csv_save_status'] == 'Disabled'
    assert data['timestamp'].endswith('+00:00')
    assert data['filename'].endswith('.image')
    assert 'SENSITIVE_NAME' not in result.text
    assert '0000000000' not in caplog.text
    assert not Path(storage.CSV_LOG_FILE).exists()


@pytest.mark.parametrize('mime', ['text/plain', 'image/gif', 'application/pdf'])
def test_reject_content_types(client, png, mime):
    assert client.post('/extract/', files={'file': ('test', png, mime)}).status_code == 400


def test_decode_and_pixel_limits(client, png, monkeypatch):
    assert client.post('/extract/', files={'file': ('x.png', b'bad', 'image/png')}).status_code == 400
    monkeypatch.setattr(routes, 'MAX_IMAGE_PIXELS', 100)
    assert client.post('/extract/', files={'file': ('x.png', png, 'image/png')}).status_code == 400


def test_gif_disguised_as_png(client):
    data = io.BytesIO()
    Image.new('RGB', (64, 64)).save(data, format='GIF')
    assert client.post('/extract/', files={'file': ('x.png', data.getvalue(), 'image/png')}).status_code == 400


def test_upload_byte_limit(client, png, monkeypatch):
    monkeypatch.setattr(routes, 'MAX_UPLOAD_BYTES', 10)
    assert client.post('/extract/', files={'file': ('x.png', png, 'image/png')}).status_code == 413


def test_body_limit_before_multipart(client):
    assert client.post('/extract/', content=b'', headers={'Content-Length': '999999999'}).status_code == 413


def test_chunked_body_limit_without_content_length(monkeypatch):
    import api.security as security
    monkeypatch.setattr(security, 'MAX_BODY_BYTES', 8)
    called = []
    async def app(*args):
        called.append(True)
    guard = RequestGuard(app, 'test-only')
    chunks = iter([{'type': 'http.request', 'body': b'12345', 'more_body': True},
                   {'type': 'http.request', 'body': b'67890', 'more_body': False}])
    sent = []
    async def receive():
        return next(chunks)
    async def send(message):
        sent.append(message)
    asyncio.run(guard({'type': 'http', 'headers': [(b'authorization', b'Bearer test-only')]}, receive, send))
    assert sent[0]['status'] == 413
    assert not called
    assert guard.slots.acquire(False)
    assert guard.slots.acquire(False)
    guard.slots.release()
    guard.slots.release()


def test_inference_busy(client, png):
    routes.inference_lock.acquire()
    try:
        assert client.post('/extract/', files={'file': ('x.png', png, 'image/png')}).status_code == 503
    finally:
        routes.inference_lock.release()


def test_slow_body_timeout_and_admission_limit(monkeypatch):
    import api.security as security
    monkeypatch.setattr(security, 'BODY_TIMEOUT_SECONDS', 0.01)
    async def app(*args):
        raise AssertionError('Request should be rejected before reaching application')
    guard = RequestGuard(app, 'test-only')
    scope = {'type': 'http', 'headers': [(b'authorization', b'Bearer test-only')]}
    async def receive():
        await asyncio.sleep(10)
    sent = []
    async def send(message):
        sent.append(message)
    asyncio.run(guard(scope, receive, send))
    assert sent[0]['status'] == 408
    guard.slots.acquire()
    guard.slots.acquire()
    try:
        sent.clear()
        asyncio.run(guard(scope, receive, send))
        assert sent[0]['status'] == 503
    finally:
        guard.slots.release()
        guard.slots.release()


def test_cancelled_request_keeps_native_inference_serialized(png, fake_ocr):
    from threading import Event
    entered, finish = Event(), Event()
    def blocked(image):
        entered.set()
        assert finish.wait(5)
        return 'synthetic text'
    fake_ocr.extract_text_sync = blocked
    async def scenario():
        task = asyncio.create_task(asyncio.to_thread(routes.run_pipeline, png))
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert routes.inference_lock.locked()
            with pytest.raises(Exception) as error:
                routes.run_pipeline(png)
            assert error.value.status_code == 503
        finally:
            finish.set()
    asyncio.run(scenario())
    assert not routes.inference_lock.locked()


def test_errors_redacted_and_lock_released(client, png, fake_ocr):
    fake_ocr.extract_text_sync = Mock(side_effect=RuntimeError('PRIVATE INTERNAL PATH'))
    result = client.post('/extract/', files={'file': ('x.png', png, 'image/png')})
    assert result.status_code == 503
    assert 'PRIVATE' not in result.text
    assert not routes.inference_lock.locked()


def test_empty_ocr(client, png, fake_ocr):
    fake_ocr.extract_text_sync = lambda image: ''
    assert client.post('/extract/', files={'file': ('x.png', png, 'image/png')}).status_code == 422


def test_persistence_and_pagination(client, png, fake_ocr, monkeypatch):
    monkeypatch.setattr(routes, 'STORE_RECORDS', True)
    for _ in range(2):
        assert client.post('/extract/', files={'file': ('synthetic.png', png, 'image/png')}).status_code == 200
    assert len(client.get('/records/?limit=1&offset=1').json()['records']) == 1
    assert client.get('/records/?limit=101').status_code == 422
    assert client.get('/records/?offset=-1').status_code == 422


def test_corrupt_storage_refused_without_disclosure(client, png, fake_ocr, monkeypatch):
    monkeypatch.setattr(routes, 'STORE_RECORDS', True)
    path = Path(storage.CSV_LOG_FILE)
    path.write_text('PRIVATE malformed header\n', encoding='utf-8')
    result = client.get('/records/')
    assert result.status_code == 503 and 'PRIVATE' not in result.text
    assert client.post('/extract/', files={'file': ('test.png', png, 'image/png')}).status_code == 503
    assert path.read_text() == 'PRIVATE malformed header\n'


def test_formula_neutralization_and_capacity(client, monkeypatch):
    storage.save_to_csv('test', 'test', '=1+1', {'English_Name': '  @SUM(1)'})
    row = storage.get_all_records()[0]
    assert row['Filename'] == "'=1+1"
    assert row['English Name'] == "'  @SUM(1)"
    monkeypatch.setattr(storage, 'MAX_RECORDS', 1)
    with pytest.raises(ValueError):
        storage.save_to_csv('second', 'test', 'test', {})


def test_date_validation():
    assert storage.parse_id_data('99/99/9999')['Date_of_Birth'] == 'N/A'
    assert storage.parse_id_data('29/02/2001')['Date_of_Birth'] == 'N/A'
    assert storage.parse_id_data('29/02/2000')['Date_of_Birth'] == '29/02/2000'


def make_tar(path, extra=None):
    with tarfile.open(path, 'w') as archive:
        for name in ('inference.pdmodel', 'inference.pdiparams'):
            member = tarfile.TarInfo('wrapper/' + name)
            member.size = 4
            archive.addfile(member, io.BytesIO(b'test'))
        if extra is not None:
            archive.addfile(extra, io.BytesIO(b'x' * extra.size) if extra.isfile() else None)


def test_model_archive_success_and_no_overwrite(tmp_path):
    archive = tmp_path/'source.tar'
    make_tar(archive)
    destination = tmp_path/'model'
    models.extract_model(archive, destination)
    assert (destination/'inference.pdmodel').read_bytes() == b'test'
    with pytest.raises(ValueError):
        models.extract_model(archive, destination)


@pytest.mark.parametrize('name,kind', [('../escape', tarfile.REGTYPE),
    ('/absolute', tarfile.REGTYPE), ('C:/escape', tarfile.REGTYPE),
    ('wrapper/link', tarfile.SYMTYPE), ('wrapper/link', tarfile.LNKTYPE),
    ('wrapper/device', tarfile.CHRTYPE), ('wrapper/inference.pdmodel', tarfile.REGTYPE),
    ('wrapper/unexpected.py', tarfile.REGTYPE), ('wrapper\\escape', tarfile.REGTYPE)])
def test_malicious_archives_rejected(tmp_path, name, kind):
    extra = tarfile.TarInfo(name)
    extra.type = kind
    extra.linkname = '../escape'
    extra.size = 1 if kind == tarfile.REGTYPE else 0
    archive = tmp_path/'bad.tar'
    make_tar(archive, extra)
    with pytest.raises(ValueError):
        models.extract_model(archive, tmp_path/'model')
    assert not (tmp_path/'model').exists()
    assert not (tmp_path/'escape').exists()


def test_archive_expansion_limit(tmp_path, monkeypatch):
    archive = tmp_path/'source.tar'
    make_tar(archive)
    monkeypatch.setattr(models, 'MAX_EXTRACT_BYTES', 3)
    with pytest.raises(ValueError):
        models.extract_model(archive, tmp_path/'model')


def test_download_checksum_and_verified_tls(tmp_path, monkeypatch):
    archive = tmp_path/'source.tar'
    make_tar(archive)
    payload = archive.read_bytes()
    seen = []
    def build(*handlers):
        seen.extend(handlers)
        return types.SimpleNamespace(open=lambda *a, **k: io.BytesIO(payload))
    monkeypatch.setattr(models.urllib.request, 'build_opener', build)
    with pytest.raises(ValueError, match='checksum'):
        models.download_and_extract(models.URLS['det'], tmp_path/'bad', '0' * 64)
    assert not (tmp_path/'bad').exists()
    models.download_and_extract(models.URLS['det'], tmp_path/'good', hashlib.sha256(payload).hexdigest())
    import ssl
    assert seen[0]._context.verify_mode == ssl.CERT_REQUIRED
    assert seen[0]._context.check_hostname
    assert (tmp_path/'good'/'inference.pdmodel').exists()


def test_download_size_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(models, 'MAX_DOWNLOAD_BYTES', 3)
    monkeypatch.setattr(models.urllib.request, 'build_opener', lambda *args:
                        types.SimpleNamespace(open=lambda *a, **k: io.BytesIO(b'toolarge')))
    with pytest.raises(ValueError, match='too large'):
        models.download_and_extract(models.URLS['det'], tmp_path/'model', '0' * 64)


def test_redirect_and_untrusted_url_rejected(tmp_path):
    with pytest.raises(ValueError):
        models.NoRedirect().redirect_request(None, None, 302, '', {}, 'http://example.invalid')
    with pytest.raises(ValueError):
        models.download_and_extract('http://example.invalid', tmp_path/'model', '0' * 64)


def test_geometry_and_padding(monkeypatch):
    # Only the ONNX session is substituted; actual OpenCV transforms are tested.
    monkeypatch.setitem(sys.modules, 'onnxruntime', types.ModuleType('onnxruntime'))
    from services.image_service import ImageProcessor
    import numpy as np
    processor = ImageProcessor.__new__(ImageProcessor)
    processor.image_size = 224
    processor.input_name = 'input'
    processor.output_name = 'output'
    processor.session = types.SimpleNamespace(run=lambda *args: [np.zeros((4, 224, 224))])
    processor.heatmap2keypoints = lambda _: [[20, 20], [200, 20], [200, 200], [20, 200]]
    result = processor.process(Image.new('RGB', (224, 224)), 15)
    assert result.size == (1054, 1054)
    processor.heatmap2keypoints = lambda _: [[20, 20]] * 4
    with pytest.raises(ValueError):
        processor.process(Image.new('RGB', (224, 224)))
    assert processor.pad_if_needed(np.ones((221, 224, 3), dtype='uint8'), 224)[1].sum() > 0
