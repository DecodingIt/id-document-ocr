import asyncio
import hmac
import time
from threading import BoundedSemaphore
from starlette.responses import JSONResponse
from config import MAX_BODY_BYTES
BODY_TIMEOUT_SECONDS = 30

class RequestGuard:
    """Authenticate and bound requests before multipart parsing/model loading."""
    def __init__(self, app, api_key):
        self.app = app
        self.key = api_key.encode('utf-8')
        self.slots = BoundedSemaphore(2)

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        async def reject(status, message):
            response = JSONResponse({'detail': message}, status_code=status,
                                    headers={'Cache-Control': 'no-store'})
            await response(scope, receive, send)
        auth = [v for k, v in scope['headers'] if k.lower() == b'authorization']
        if len(auth) != 1 or not hmac.compare_digest(auth[0], b'Bearer ' + self.key):
            return await reject(401, 'Authentication required.')
        if not self.slots.acquire(blocking=False):
            return await reject(503, 'Server busy. Try again later.')
        try:
            lengths = [v for k, v in scope['headers'] if k.lower() == b'content-length']
            if lengths:
                if len(lengths) != 1 or not lengths[0].isdigit():
                    return await reject(400, 'Invalid request length.')
                if len(lengths[0]) > 12 or int(lengths[0]) > MAX_BODY_BYTES:
                    return await reject(413, 'Request too large.')
            body = bytearray()
            deadline = time.monotonic() + BODY_TIMEOUT_SECONDS
            while True:
                try:
                    message = await asyncio.wait_for(receive(), timeout=max(0, deadline - time.monotonic()))
                except asyncio.TimeoutError:
                    return await reject(408, 'Request body timed out.')
                if message['type'] == 'http.disconnect':
                    return
                chunk = message.get('body', b'')
                if len(body) + len(chunk) > MAX_BODY_BYTES:
                    return await reject(413, 'Request too large.')
                body.extend(chunk)
                if not message.get('more_body', False):
                    break
            delivered = False
            async def replay():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {'type': 'http.request', 'body': bytes(body), 'more_body': False}
                return await receive()
            async def private_send(message):
                if message['type'] == 'http.response.start':
                    message['headers'] = list(message.get('headers', [])) + [
                        (b'cache-control', b'no-store'), (b'x-content-type-options', b'nosniff')]
                await send(message)
            await self.app(scope, replay, private_send)
        finally:
            self.slots.release()
