"""DB lookup, model execution and LLM tool-result binding in the shipped dashboard controller."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest

from homeshop_runtime.chat import ChatCompletions
from homeshop_runtime.predictor import Predictor
from homeshop_runtime.server import Application, PACKAGE, REPO, make_handler
from homeshop_runtime.service import DemoService
from test_homeshop_runtime_api import ProviderFixture, running


def chromium():
    candidates = [os.environ.get("CHROME_BIN"), shutil.which("google-chrome"), shutil.which("chromium"),
                  shutil.which("chromium-browser"), "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                  "C:/Program Files/Google/Chrome/Application/chrome.exe",
                  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"]
    return next((candidate for candidate in candidates if candidate and Path(candidate).is_file()), None)


class LiveDashboardTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node") and chromium(), "Node and Chromium are required for browser interaction tests")
    def test_selection_and_llm_prediction(self):
        store = PACKAGE / "artifacts"
        service = DemoService(store / "demo_pairs.sqlite", Predictor(store / "tv_model.json.gz"))
        with running(ProviderFixture) as remote:
            provider = ChatCompletions(remote + "/v1", "fixture", "test-key")
            app = Application(service, REPO / "dashboard/md-promo-site/dist", provider)
            with running(make_handler(app)) as base, tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
                flags = ["--headless", "--disable-gpu", "--disable-background-networking", "--no-first-run",
                         "--remote-debugging-port=0", f"--user-data-dir={profile}"]
                if getattr(os, "geteuid", lambda: -1)() == 0:
                    flags.append("--no-sandbox")
                browser = subprocess.Popen([chromium(), *flags, "about:blank"], stdout=subprocess.DEVNULL,
                                           stderr=subprocess.DEVNULL)
                try:
                    endpoint = Path(profile) / "DevToolsActivePort"
                    for _ in range(120):
                        if endpoint.is_file() and endpoint.stat().st_size:
                            break
                        if browser.poll() is not None:
                            self.fail("Headless Chromium exited before opening the test page")
                        time.sleep(0.1)
                    port = endpoint.read_text().splitlines()[0]
                    result = subprocess.run(["node", str(REPO / "tests/homeshop_live_dashboard.mjs"), base, port],
                                            capture_output=True, text=True, encoding="utf-8", timeout=90)
                    self.assertEqual(result.returncode, 0, result.stderr)
                finally:
                    browser.terminate()
                    browser.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
