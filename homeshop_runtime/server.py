"""Serve the ten-pair home-shopping dashboard, read-only plan API and live forecast tools."""

import argparse
import base64
from collections import deque
import hmac
import json
import logging
import mimetypes
import os
from pathlib import Path
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

from .chat import chat, provider_from_env
from .search import search_plans
from .service import DemoService, RequestError


PACKAGE = Path(__file__).resolve().parent
REPO = PACKAGE.parent
MAX_BODY = 128 * 1024
STATIC_TYPES = {".html", ".css", ".js", ".png", ".svg", ".webp", ".ico", ".jpg", ".jpeg", ".woff2"}
LOG = logging.getLogger(__name__)


def load_env_file(path):
    """Read explicit KEY=VALUE configuration; the process environment takes precedence."""
    known = set()
    for index, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        name, separator, value = stripped.partition("=")
        name, value = name.strip(), value.strip()
        if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) or name in known:
            raise ValueError(f"Invalid or duplicate environment entry on line {index} in {path}")
        if value.startswith(('"', "'")):
            if len(value) < 2 or value[-1] != value[0]:
                raise ValueError(f"Unclosed quoted environment value on line {index} in {path}")
            value = value[1:-1]
        known.add(name)
        os.environ.setdefault(name, value)


class Application:
    def __init__(self, service, site, provider=None, username="", password=""):
        self.service, self.site, self.provider = service, Path(site).resolve(), provider
        if not (self.site / "index.html").is_file():
            raise ValueError("Dashboard index.html is missing")
        if bool(username) != bool(password) or ":" in username:
            raise ValueError("Configure both DEMO_USER (without colon) and DEMO_PASSWORD")
        self.credential = b"Basic " + base64.b64encode(f"{username}:{password}".encode()) if username else None
        self.chat_requests, self.rate_lock = deque(), threading.Lock()
        self.chat_slots = threading.BoundedSemaphore(4)

    def chat(self, payload):
        if self.provider is None:
            return chat(self.service, None, payload)
        return self._ask(chat, self.service, self.provider, payload)

    def search(self, payload):
        if self.provider is None:
            return search_plans(self.service, None, payload)
        return self._ask(search_plans, self.service, self.provider, payload)

    def _ask(self, operation, *args):
        if not self.chat_slots.acquire(blocking=False):
            raise RequestError("채팅 요청을 처리 중입니다. 잠시 뒤 다시 시도해 주세요.", 429)
        try:
            with self.rate_lock:
                now = time.monotonic()
                while self.chat_requests and self.chat_requests[0] < now - 60:
                    self.chat_requests.popleft()
                if len(self.chat_requests) >= 20:
                    raise RequestError("채팅 요청이 많습니다. 잠시 뒤 다시 시도해 주세요.", 429)
                self.chat_requests.append(now)
            return operation(*args)
        finally:
            self.chat_slots.release()


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        server_version = "PromoDemo"
        sys_version = ""
        timeout = 20

        def send_body(self, status, content_type, data, headers=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def send_json(self, data, status=200, headers=None):
            self.send_body(status, "application/json; charset=utf-8",
                           json.dumps(data, ensure_ascii=False, allow_nan=False).encode(), headers)

        def authorized(self):
            value = self.headers.get("Authorization", "").encode("latin-1")
            if app.credential is None or hmac.compare_digest(value, app.credential):
                return True
            self.send_json({"error": "시연 계정 인증이 필요합니다."}, 401,
                           {"WWW-Authenticate": 'Basic realm="Promotion demo", charset="UTF-8"'})
            return False

        def static(self, route):
            name = unquote(route.lstrip("/")) or "index.html"
            if "\x00" in name or "\\" in name:
                raise RequestError("없는 파일입니다.", 404)
            resource = (app.site / name).resolve()
            if not resource.is_relative_to(app.site) or resource.suffix.lower() not in STATIC_TYPES or not resource.is_file():
                raise RequestError("없는 파일입니다.", 404)
            filetype = mimetypes.guess_type(resource.name)[0] or "application/octet-stream"
            if filetype.startswith("text/") or filetype in {"application/javascript", "image/svg+xml"}:
                filetype += "; charset=utf-8"
            self.send_body(200, filetype, resource.read_bytes())

        def json_input(self):
            if self.headers.get_content_type() != "application/json":
                raise RequestError("application/json 형식이 필요합니다.", 415)
            if self.headers.get("Transfer-Encoding"):
                raise RequestError("Content-Length가 있는 JSON 요청이 필요합니다.")
            try:
                size = int(self.headers["Content-Length"])
            except (TypeError, ValueError):
                raise RequestError("Content-Length가 필요합니다.", 411) from None
            if not 0 < size <= MAX_BODY:
                raise RequestError("지원하는 요청 크기를 벗어났습니다.", 413)
            try:
                item = json.loads(self.rfile.read(size).decode("utf-8"))
            except (ValueError, UnicodeError, RecursionError):
                raise RequestError("JSON 형식을 확인해 주세요.") from None
            if not isinstance(item, dict):
                raise RequestError("JSON 객체가 필요합니다.")
            return item

        def dispatch(self):
            path = urlsplit(self.path).path
            if self.command in ("GET", "HEAD") and path == "/healthz":
                return self.send_json({"ok": True, "plan_count": len(app.service.plan_ids),
                                       "model_version": app.service.predictor.model_version})
            if not self.authorized():
                return
            if self.command in ("GET", "HEAD"):
                if path == "/api/demo/plans":
                    return self.send_json(dict(app.service.list_plans(), llm_configured=app.provider is not None,
                                               model_version=app.service.predictor.model_version))
                match = re.fullmatch(r"/api/demo/plans/(\d{1,18})", path)
                if match:
                    return self.send_json(app.service.get_plan(int(match[1])))
                if path.startswith("/api/"):
                    raise RequestError("없는 API 경로입니다.", 404)
                return self.static(path)
            if path not in ("/api/demo/chat", "/api/demo/predict", "/api/demo/search"):
                raise RequestError("없는 API 경로입니다.", 404)
            # For browser requests, accept same-origin writes only. Normal CLI and test clients omit Origin.
            origin = self.headers.get("Origin")
            if origin and urlsplit(origin).netloc.lower() != self.headers.get("Host", "").lower():
                raise RequestError("시연 대시보드와 동일한 주소에서 요청해 주세요.", 403)
            payload = self.json_input()
            if path == "/api/demo/search":
                return self.send_json(app.search(payload))
            if path == "/api/demo/chat":
                return self.send_json(app.chat(payload))
            if set(payload) == {"broadcast_id", "proposal"}:
                return self.send_json(app.service.predict_proposal(payload["broadcast_id"], payload["proposal"]))
            if set(payload) != {"broadcast_id", "setting"}:
                raise RequestError("broadcast_id와 setting 두 입력이 필요합니다.")
            return self.send_json(app.service.predict(payload["broadcast_id"], payload["setting"]))

        def handle_request(self):
            try:
                self.dispatch()
            except RequestError as exc:
                self.send_json({"error": str(exc)}, exc.status)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                self.close_connection = True
            except Exception:
                LOG.exception("Unexpected demo request failure")
                self.send_json({"error": "서버에서 요청을 처리하지 못했습니다."}, 500)

        do_GET = do_HEAD = do_POST = handle_request

    return Handler


def create_app():
    from .predictor import Predictor
    model = Predictor(os.environ.get("HOMESHOP_MODEL") or PACKAGE / "artifacts/tv_model.json.gz")
    service = DemoService(os.environ.get("HOMESHOP_DB") or PACKAGE / "artifacts/demo_pairs.sqlite", model)
    site = os.environ.get("HOMESHOP_STATIC_DIR") or REPO / "dashboard/md-promo-site/dist"
    return Application(service, site, provider_from_env(), os.environ.get("DEMO_USER", ""), os.environ.get("DEMO_PASSWORD", ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, help="Read the service environment from a UTF-8 KEY=VALUE file")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    args = parser.parse_args()
    if args.env_file:
        load_env_file(args.env_file)
    logging.basicConfig(level=logging.INFO)
    app = create_app()
    with ThreadingHTTPServer((args.host, args.port), make_handler(app)) as server:
        LOG.info("Serving %d broadcast pairs on %s:%d; LLM %s", len(app.service.plan_ids), args.host, server.server_port,
                 "configured" if app.provider else "offline")
        server.serve_forever()


if __name__ == "__main__":
    main()
