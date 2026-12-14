import importlib.util
import unittest
from html.parser import HTMLParser

AVAILABLE = importlib.util.find_spec("fastapi") and importlib.util.find_spec("httpx")


class References(HTMLParser):
    def __init__(self):
        super().__init__()
        self.assets = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "script" and "src" in attrs:
            self.assets.append(attrs["src"])
        if tag == "link" and attrs.get("rel") == "stylesheet":
            self.assets.append(attrs["href"])


@unittest.skipUnless(AVAILABLE, "Service dependencies required")
class OperatorUITests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from service.app import app
        self.client = TestClient(app)

    def test_workspace_is_delivered_with_local_assets_and_csp(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        csp = response.headers["content-security-policy"]
        self.assertIn("script-src 'self'", csp)
        self.assertNotIn("unsafe-inline", csp)
        self.assertIn("frame-ancestors 'none'", csp)
        refs = References()
        refs.feed(response.text)
        self.assertTrue(refs.assets)
        for asset in refs.assets:
            self.assertTrue(asset.startswith("/static/"))
            self.assertEqual(self.client.get(asset).status_code, 200)

    def test_ui_does_not_replace_api_errors_or_missing_assets(self):
        self.assertEqual(self.client.get("/static/missing.js").status_code, 404)
        self.assertEqual(self.client.post("/v1/answer", json={"text": "card"}).status_code, 503)
        self.assertNotIn("/", self.client.get("/openapi.json").json()["paths"])


if __name__ == "__main__":
    unittest.main()
