"""Release voice sessions when the transport ends without a stop message."""

from __future__ import annotations

from fastrtc import Stream
from starlette.types import ASGIApp, Receive, Scope, Send


class StreamCleanupMiddleware:
    def __init__(self, app: ASGIApp, stream: Stream) -> None:
        self.app, self.stream = app, stream

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "websocket":
            await self.app(scope, receive, send)
            return
        try:
            await self.app(scope, receive, send)
        finally:
            # FastRTC's stop-message path releases the entry itself. An abrupt
            # socket close leaves its WebSocketHandler registered. Match this
            # exact ASGI scope so another connection can never be cancelled.
            for identifier, connections in tuple(self.stream.connections.items()):
                selected = [
                    connection
                    for connection in connections
                    if getattr(getattr(connection, "websocket", None), "scope", None) is scope
                ]
                if selected:
                    for connection in selected:
                        pause = getattr(connection, "stream_handler", None)
                        if pause is not None:
                            session = getattr(getattr(pause, "fn", None), "session", None)
                            if session is not None and session.trace:
                                session.trace.mark("client_disconnected")
                            pause.shutdown()
                    self.stream.clean_up(identifier)
