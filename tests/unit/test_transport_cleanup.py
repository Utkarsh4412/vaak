import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vaak.transport import StreamCleanupMiddleware


def test_abrupt_disconnect_releases_only_the_matching_session():
    async def exercise():
        current = {"type": "websocket"}
        other = {"type": "websocket"}
        pause = MagicMock()
        other_pause = MagicMock()
        connections = {
            "current": [
                SimpleNamespace(websocket=SimpleNamespace(scope=current), stream_handler=pause)
            ],
            "other": [
                SimpleNamespace(websocket=SimpleNamespace(scope=other), stream_handler=other_pause)
            ],
        }
        stream = SimpleNamespace(
            connections=connections,
            clean_up=MagicMock(side_effect=lambda key: connections.pop(key)),
        )

        async def aborted(scope, receive, send):
            raise ConnectionError("client left without a stop message")

        middleware = StreamCleanupMiddleware(aborted, stream)  # type: ignore[arg-type]
        with pytest.raises(ConnectionError):
            await middleware(current, None, None)
        pause.shutdown.assert_called_once()
        pause.fn.session.trace.mark.assert_called_once_with("client_disconnected")
        other_pause.shutdown.assert_not_called()
        assert set(connections) == {"other"}

    asyncio.run(exercise())
