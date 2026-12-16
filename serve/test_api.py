"""Exercise the real ASGI server and both exported checkpoints, without HTTP clients."""
import json
import unittest
from unittest.mock import patch

from . import api


async def request(path="/api/analyze", data=None, method="POST", origin=api.SITE, extra=None):
    raw = json.dumps(data).encode() if data is not None else b""
    headers = {"content-type": "application/json", "origin": origin, **(extra or {})}
    scope = {"type": "http", "method": method, "path": path, "query_string": b"",
             "headers": [(k.encode(), v.encode()) for k, v in headers.items()],
             "scheme": "https", "server": ("testserver", 443), "http_version": "1.1"}
    messages = []
    async def receive():
        return {"type": "http.request", "body": raw, "more_body": False}
    async def send(message):
        messages.append(message)
    await api.app(scope, receive, send)
    return messages[0]["status"], dict(messages[0]["headers"]), messages[1]["body"]


class LiveTests(unittest.IsolatedAsyncioTestCase):
    async def test_service(self):
        async with api.start(api.app):
            code, headers, data = await request("/api/status", method="GET")
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(data), {k: api.NAMES for k in api.BUNDLES})
            code, headers, _ = await request(method="OPTIONS", extra={
                "access-control-request-method": "POST",
                "access-control-request-headers": "content-type"})
            self.assertEqual(code, 200)
            self.assertEqual(headers[b"access-control-allow-origin"], api.SITE.encode())
            scores = []
            for suffix in api.BUNDLES:
                code, headers, data = await request(data={"text": "Lunch at noon? example.org", "suffix": suffix})
                self.assertEqual(code, 200)
                self.assertEqual(headers[b"cache-control"], b"no-store")
                rows = json.loads(data)
                self.assertEqual(rows[1]["text"], "Lunch at noon?")
                for row in rows:
                    self.assertEqual(set(row["models"]), set(api.NAMES))
                    self.assertTrue(all(0 <= s["score"] <= 1 for s in row["models"].values()))
                scores.append(rows[0]["models"])
            self.assertNotEqual(*scores)

    async def test_input_limits_and_errors(self):
        for value in ("", "  ", "x"*601, "hi "*81, 4, ["bad"], "\ud800"):
            code, _, _ = await request(data={"text": value})
            self.assertEqual(code, 400)
        for payload in ({"text":"hi","suffix":"unrecognized"}, {"text":"hi","field":1}, None):
            self.assertEqual((await request(data=payload))[0], 400)
        self.assertEqual((await request(data={"text":"x"*9000}))[0],413)
        self.assertEqual((await request(data={"text":"hi"},origin="https://example.org"))[0],403)
        self.assertEqual((await request(extra={"content-type":"text/plain"}))[0],415)
        async with api.busy:
            self.assertEqual((await request(data={"text":"hi"}))[0],429)
        with patch.object(api,"predict",side_effect=ValueError("secret")):
            code, _, data = await request(data={"text":"private example"})
            self.assertEqual(code,503)
            self.assertNotIn(b"secret",data)
            self.assertNotIn(b"private example",data)


if __name__ == "__main__":
    unittest.main()
