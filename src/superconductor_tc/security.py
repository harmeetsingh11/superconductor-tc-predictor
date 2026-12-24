"""Web hardening for the public service: request-size limit and browser security headers.

- `BodySizeLimitMiddleware` rejects request bodies larger than a limit with 413 while they
  arrive, before they are read into memory (the API's own limits, such as 1,000 formulas
  of 200 characters, are only checked after a body has been read).
- `content_security_policy` builds a strict Content-Security-Policy for the demo page:
  only its own inline script and stylesheet may run (pinned by SHA-256 hash, computed from
  the page itself so they always match), it may only call this service, and it may only be
  embedded by itself or by Hugging Face Spaces.
"""

from __future__ import annotations

import base64
import hashlib
import re

# The largest request the service accepts. A full /screen request (1,000 formulas of up
# to 200 characters) is about 200 KB of JSON at most.
MAX_BODY_BYTES = 256 * 1024

# Sent with every response.
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",  # never guess a different content type
    "Referrer-Policy": "no-referrer",
}


class BodySizeLimitMiddleware:
    """Pure ASGI middleware: 413 for bodies over `max_bytes`, declared or streamed."""

    def __init__(self, app, max_bytes: int = MAX_BODY_BYTES):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        declared = dict(scope["headers"]).get(b"content-length")
        if declared is not None and (not declared.isdigit() or int(declared) > self.max_bytes):
            return await self._reject(send)

        # Bodies streamed without a Content-Length are counted as they arrive. Past the
        # limit, this middleware answers 413 itself, tells the app the client has gone
        # (so it stops reading), and drops whatever the app tries to send afterwards.
        received = 0
        rejected = False

        async def limited_receive():
            nonlocal received, rejected
            if rejected:
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    rejected = True
                    await self._reject(send)
                    return {"type": "http.disconnect"}
            return message

        async def guarded_send(message):
            if not rejected:
                await send(message)

        await self.app(scope, limited_receive, guarded_send)

    async def _reject(self, send):
        body = b'{"detail":"Request body too large (limit %d bytes)."}' % self.max_bytes
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    (b"connection", b"close"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


def _sha256_source(block: str) -> str:
    digest = hashlib.sha256(block.encode("utf-8")).digest()
    return f"'sha256-{base64.b64encode(digest).decode()}'"


def content_security_policy(
    page: str, script_sources: tuple[str, ...] = (), frame_ancestors: bool = True
) -> str:
    """Strict CSP allowing exactly the page's inline <script> and <style> blocks.

    script_sources adds sources such as "'self'" (the static site loads browser.js);
    frame_ancestors=False leaves out the directive browsers ignore in a <meta> tag.
    """
    scripts = re.findall(r"<script>(.*?)</script>", page, flags=re.DOTALL)
    styles = re.findall(r"<style>(.*?)</style>", page, flags=re.DOTALL)
    if not scripts or not styles:
        raise ValueError("expected inline <script> and <style> blocks in the page")
    directives = [
        "default-src 'none'",
        "script-src " + " ".join([*script_sources, *(_sha256_source(s) for s in scripts)]),
        "style-src " + " ".join(_sha256_source(s) for s in styles),
        "connect-src 'self'",  # the page only calls this service (or loads its model files)
        "img-src 'self' data:",
        "base-uri 'none'",
        "form-action 'none'",  # forms are handled by the script, never submitted
    ]
    if frame_ancestors:
        directives.append("frame-ancestors 'self' https://huggingface.co")  # Spaces embeds it
    return "; ".join(directives)
