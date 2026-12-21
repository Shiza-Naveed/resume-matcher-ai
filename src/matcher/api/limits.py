"""Pure-ASGI request body limit that also covers chunked uploads (no Content-Length header).

A Content-Length check alone is bypassed by ``Transfer-Encoding: chunked``. Here the bytes actually
received are counted; once the limit is crossed we stop feeding the app and answer 413.
"""
from __future__ import annotations

import json


class BodyLimitMiddleware:
    def __init__(self, app, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def _respond(self, send, status: int, detail: str) -> None:
        body = json.dumps({"detail": detail}).encode()
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        declared = dict(scope["headers"]).get(b"content-length")
        if declared is not None:
            try:
                if int(declared) > self.max_bytes:
                    return await self._respond(send, 413, f"request body exceeds {self.max_bytes} bytes")
            except ValueError:
                return await self._respond(send, 400, "invalid Content-Length header")

        state = {"seen": 0, "tripped": False, "replaced": False}

        async def limited_receive():
            if state["tripped"]:
                return {"type": "http.request", "body": b"", "more_body": False}
            message = await receive()
            if message["type"] == "http.request":
                state["seen"] += len(message.get("body", b""))
                if state["seen"] > self.max_bytes:  # stop reading: nothing more is buffered
                    state["tripped"] = True
                    return {"type": "http.request", "body": b"", "more_body": False}
            return message

        async def guarded_send(message):
            if state["tripped"]:  # whatever the app answers to the truncated body is replaced by 413
                if message["type"] == "http.response.start" and not state["replaced"]:
                    state["replaced"] = True
                    await self._respond(send, 413, f"request body exceeds {self.max_bytes} bytes")
                return
            await send(message)

        await self.app(scope, limited_receive, guarded_send)
