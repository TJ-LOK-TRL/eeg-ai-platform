import json
from typing import FrozenSet

from starlette.types import ASGIApp, Receive, Scope, Send

# CSRF defence for cookie-authenticated requests, on top of the session
# cookie's own SameSite=Lax.
#
# Every state-changing request must carry a custom header. A browser only
# lets a page on another origin send a custom header after a CORS preflight,
# which this API only grants to its configured origins - so a forged
# cross-site form post or fetch can never include it, while the app's own
# frontend (same origin through the dev proxy, or an allowed origin) always
# does. Unlike checking the Origin header, this needs no list of every
# hostname/port the site is reached through (localhost, port forwards, LAN
# IPs, a reverse proxy, ...).

CSRF_HEADER: bytes = b'x-requested-with'
_SAFE_METHODS: FrozenSet[str] = frozenset({'GET', 'HEAD', 'OPTIONS'})


class CsrfHeaderMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app: ASGIApp = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope['type'] == 'http' and scope['method'] not in _SAFE_METHODS:
            header_names = {name.lower() for name, _ in scope['headers']}
            if CSRF_HEADER not in header_names:
                await _reject(send)
                return
        await self.app(scope, receive, send)


async def _reject(send: Send) -> None:
    body: bytes = json.dumps({'detail': 'Missing X-Requested-With header.'}).encode()
    await send({
        'type': 'http.response.start',
        'status': 403,
        'headers': [(b'content-type', b'application/json'), (b'content-length', str(len(body)).encode())],
    })
    await send({'type': 'http.response.body', 'body': body})
