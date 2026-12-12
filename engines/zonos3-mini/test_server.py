"""Exercise streaming and validation with no models, clips or GPU."""
import asyncio
import unittest
from unittest.mock import patch

import httpx
import numpy as np
from fastapi import HTTPException

import server


class Adapter(unittest.IsolatedAsyncioTestCase):
    def test_validation(self):
        with patch.dict(server.voices, {"test": {"langs": ["pt"]}}), patch.object(server, "ids", {"test": "42"}):
            for body in ({"voice": "../test"}, {"lang": "xx"}, {"voice": "test", "lang": "en"},
                         {"params": {"seed": True}}, {"params": {"seed": -1}},
                         {"params": {"speed": 1}}, {"speed": 2}, {"input": "   "},
                         {"stream": True, "response_format": "wav"}):
                with self.subTest(body=body), self.assertRaises(HTTPException) as caught:
                    server.plan(server.Speech(**({"input": "oi"} | body)))
                self.assertEqual(caught.exception.status_code, 400)
            plan = server.plan(server.Speech(input="oi", voice="test"))
            self.assertEqual(plan["language"], "pt_br")
            self.assertEqual(plan["speaker_embedding_id"], "42")

    async def test_disconnect_drains_before_next_request(self):
        release = asyncio.Event()
        started = []

        class Blocks(httpx.AsyncByteStream):
            async def __aiter__(self):
                data = np.array([-2., 0., 1.5], "<f4").tobytes()
                yield data[:3]
                yield data[3:]
                await release.wait()

        def respond(request):
            started.append(request)
            return httpx.Response(200, stream=Blocks())

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond), base_url="http://test") as client:
            with patch.object(server, "client", client, create=True), patch.object(server, "ids", {}), \
                    patch.object(server, "backend", create=True) as backend:
                backend.poll.return_value = None
                req = server.Speech(input="hello", stream=True)
                response = await server.speech(req)
                block = await anext(response.body_iterator)
                self.assertEqual(np.frombuffer(block, "<i2").tolist(), [-32767, 0, 32767])
                await response.body_iterator.aclose()
                second = asyncio.create_task(server.speech(server.Speech(input="next")))
                await asyncio.sleep(.01)
                self.assertEqual(len(started), 1)
                release.set()
                wav = await asyncio.wait_for(second, 2)
                self.assertEqual(wav.body[:4], b"RIFF")
                self.assertEqual(len(started), 2)


if __name__ == "__main__":
    unittest.main()
