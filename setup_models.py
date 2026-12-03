"""Download trusted, checksum-pinned model archives without general tar extraction."""
import argparse
import hashlib
import hmac
import re
import ssl
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path, PurePosixPath

URLS = {
    'det': 'https://paddleocr.bj.bcebos.com/PP-OCRv3/multilingual/Multilingual_PP-OCRv3_det_infer.tar',
    'rec': 'https://paddleocr.bj.bcebos.com/PP-OCRv3/multilingual/arabic_PP-OCRv3_rec_infer.tar',
    'cls': 'https://paddleocr.bj.bcebos.com/dygraph_v2.0/ch/ch_ppocr_mobile_v2.0_cls_infer.tar',
}
MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024
MAX_EXTRACT_BYTES = 128 * 1024 * 1024
ALLOWED = {'inference.pdmodel', 'inference.pdiparams', 'inference.pdiparams.info'}
REQUIRED = {'inference.pdmodel', 'inference.pdiparams'}

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError('Model redirects are not permitted.')

def extract_model(archive, destination):
    """Only copy allowlisted regular files into a fresh staging directory."""
    destination = Path(destination)
    if destination.exists():
        raise ValueError('Model destination already exists; choose a fresh directory.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp) / 'model'
        staging.mkdir()
        seen = set()
        total = 0
        with tarfile.open(archive, mode='r:*') as tar:
            for count, member in enumerate(tar, 1):
                if count > 100:
                    raise ValueError('Too many archive entries.')
                path = PurePosixPath(member.name)
                parts = path.parts
                if (not parts or path.is_absolute() or len(parts) > 2 or
                    any(x in ('.', '..') or not re.fullmatch(r'[A-Za-z0-9_.-]+', x) for x in parts)):
                    raise ValueError('Invalid archive path.')
                if member.isdir():
                    if len(parts) != 1:
                        raise ValueError('Unexpected directory.')
                    continue
                if not member.isfile() or path.name not in ALLOWED or path.name in seen:
                    raise ValueError('Unexpected, linked, or duplicate archive entry.')
                total += member.size
                if member.size <= 0 or total > MAX_EXTRACT_BYTES:
                    raise ValueError('Invalid or oversized model data.')
                stream = tar.extractfile(member)
                if stream is None:
                    raise ValueError('Missing model data.')
                with stream, (staging/path.name).open('xb') as output:
                    remaining = member.size
                    while remaining:
                        block = stream.read(min(1024 * 1024, remaining))
                        if not block:
                            raise ValueError('Truncated model data.')
                        output.write(block)
                        remaining -= len(block)
                seen.add(path.name)
        if not REQUIRED.issubset(seen):
            raise ValueError('Required model files missing.')
        staging.rename(destination)

def download_and_extract(url, extract_dir, expected_sha256):
    if url not in URLS.values():
        raise ValueError('Only the configured HTTPS model sources are allowed.')
    if not re.fullmatch(r'[a-fA-F0-9]{64}', expected_sha256):
        raise ValueError('Provide a trusted SHA-256 digest for each archive.')
    opener = urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=ssl.create_default_context()), NoRedirect())
    with tempfile.TemporaryDirectory() as temp:
        archive = Path(temp)/'model.tar'
        digest = hashlib.sha256()
        total = 0
        deadline = time.monotonic() + 180
        with opener.open(url, timeout=15) as response, archive.open('wb') as output:
            while True:
                if time.monotonic() > deadline:
                    raise TimeoutError('Model download timed out.')
                block = response.read(1024 * 1024)
                if not block:
                    break
                total += len(block)
                if total > MAX_DOWNLOAD_BYTES:
                    raise ValueError('Model download too large.')
                digest.update(block)
                output.write(block)
        if not hmac.compare_digest(digest.hexdigest(), expected_sha256.lower()):
            raise ValueError('Model checksum mismatch.')
        extract_model(archive, extract_dir)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='models/paddle')
    for kind in URLS:
        parser.add_argument('--' + kind + '-sha256', required=True)
    args = parser.parse_args()
    for kind, url in URLS.items():
        download_and_extract(url, Path(args.output)/kind, getattr(args, kind+'_sha256'))
    print('Models installed. Configure PADDLE_MODEL_PATH if using a custom output directory.')

if __name__ == '__main__':
    main()
