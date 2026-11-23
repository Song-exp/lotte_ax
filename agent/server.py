"""Web server for the dashboard and the chat API (docs/에이전트_설계.md 5.2). Standard library only.

    python -m agent.server --port 8000

Serves the dashboard folder, answers POST /api/chat with one agent turn, and keeps the conversation record in a
SQLite file. With INVITE_CODES set, every page and API call needs a login; without it the server is open (local use).
"""

import argparse
import contextlib
import hashlib
import hmac
import json
import os
import sqlite3
import threading
import time
import uuid
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agent import llm as llm_module
from agent.orchestrator import run_turn
from agent.payload import DEFAULT_DIR, ROOT, load
from agent.schema import ConditionError, new_condition, patched

SCREEN = "화면 입력"
MAX_BODY = 64_000
LOGIN_PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MD 프로모션 대시보드</title>
<body style="font-family:system-ui,sans-serif;max-width:360px;margin:15vh auto;padding:0 16px">
<h1 style="font-size:20px">MD 프로모션 대시보드</h1>
<form id="f"><label for="c">초대 코드</label><br>
<input id="c" type="password" autocomplete="off" style="width:100%;padding:10px;margin:8px 0;box-sizing:border-box" required>
<button style="padding:10px 16px">들어가기</button><p id="m" role="alert"></p></form>
<script>document.getElementById("f").addEventListener("submit", async event => {
  event.preventDefault();
  const response = await fetch("/api/login", {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({code: document.getElementById("c").value})});
  if (response.ok) location.reload(); else document.getElementById("m").textContent = "코드를 확인해 주세요.";
});</script></body></html>"""
TABLES = """
create table if not exists conversations (id text primary key, user text not null, started_at real not null, condition text not null);
create table if not exists turns (id integer primary key autoincrement, conversation_id text not null, at real not null,
    question text not null, kind text not null, intent text, condition text not null, data_version text not null,
    answer text, verdict text, log text not null, seconds real not null);
"""


def read_env(path: Path) -> None:
    """KEY=VALUE lines of a .env file into the environment, without overriding what is already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        name, mark, value = line.partition("=")
        if mark and name.strip() and not name.lstrip().startswith("#"):
            os.environ.setdefault(name.strip(), value.strip())


class App:
    def __init__(self, site: Path, database: Path, llm=None, invite_codes=(), secret: str = ""):
        self.site, self.database, self.llm = Path(site), Path(database), llm
        self.codes = {code.strip() for code in invite_codes if code.strip()}
        self.secret = (secret or uuid.uuid4().hex).encode("utf-8")
        self.lock = threading.Lock()
        with self.connect() as db:
            db.executescript(TABLES)

    @contextlib.contextmanager
    def connect(self):
        """A connection that commits and is closed on exit (sqlite3's own context manager leaves it open)."""
        db = sqlite3.connect(self.database)
        try:
            yield db
            db.commit()
        finally:
            db.close()

    # --- login ---
    def user_for(self, code: str) -> str | None:
        return hashlib.sha256(code.encode("utf-8")).hexdigest()[:10] if code in self.codes else None

    def cookie(self, user: str) -> str:
        return user + "." + hmac.new(self.secret, user.encode("utf-8"), hashlib.sha256).hexdigest()

    def user_of(self, cookie_header: str | None) -> str | None:
        if not self.codes:
            return "local"
        session = SimpleCookie(cookie_header or "").get("session")
        user = session.value.partition(".")[0] if session else ""
        return user if session and hmac.compare_digest(session.value, self.cookie(user)) else None

    # --- chat ---
    def chat(self, user: str, body: dict) -> dict:
        message = str(body.get("message") or "").strip()
        if not message:
            raise ValueError("message가 비어 있습니다")
        conversation = str(body.get("conversation_id") or "")
        with self.lock, self.connect() as db:
            row = db.execute("select condition from conversations where id = ? and user = ?", (conversation, user)).fetchone()
            if row is None:
                conversation = uuid.uuid4().hex
                db.execute("insert into conversations values (?, ?, ?, ?)",
                           (conversation, user, time.time(), json.dumps(new_condition(), ensure_ascii=False)))
        condition = json.loads(row[0]) if row else new_condition()
        # What the user changed on the screen since the last message takes effect before the question is read.
        condition = patched(condition, body.get("screen") or {}, source=SCREEN)
        started = time.time()
        reply = run_turn(message, condition, self.llm, load(self.site))
        seconds = time.time() - started
        log = reply.pop("log")
        with self.lock, self.connect() as db:
            db.execute("update conversations set condition = ? where id = ?",
                       (json.dumps(reply["condition"], ensure_ascii=False), conversation))
            db.execute("insert into turns (conversation_id, at, question, kind, intent, condition, data_version, answer, verdict, log, seconds)"
                       " values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                       (conversation, started, message, reply["type"], reply.get("intent"),
                        json.dumps(reply["condition"], ensure_ascii=False), reply["data_version"],
                        json.dumps(reply.get("answer"), ensure_ascii=False), json.dumps(reply.get("verdict"), ensure_ascii=False),
                        json.dumps(log, ensure_ascii=False), seconds))
        reply.pop("verdict", None)
        return {"conversation_id": conversation, **reply}

    def meta(self) -> dict:
        return {"data_version": load(self.site).data_version, "llm": self.llm is not None,
                "model": getattr(self.llm, "name", None), "login": bool(self.codes)}


def handler_for(app: App):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(app.site), **kwargs)

        def log_message(self, *args):       # the conversation record is the log; keep the console quiet
            pass

        def send_json(self, body: dict, status: int = 200, cookie: str | None = None):
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if cookie:
                self.send_header("Set-Cookie", f"session={cookie}; Path=/; HttpOnly; SameSite=Lax")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = self.path.partition("?")[0]
            if path == "/healthz":
                return self.send_json({"ok": True})
            if app.user_of(self.headers.get("Cookie")) is None:
                if path.startswith("/api/"):
                    return self.send_json({"error": "로그인이 필요합니다"}, HTTPStatus.UNAUTHORIZED)
                page = LOGIN_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                return self.wfile.write(page)
            if path == "/api/meta":
                return self.send_json(app.meta())
            if path.startswith("/api/"):
                return self.send_json({"error": "없는 경로입니다"}, HTTPStatus.NOT_FOUND)
            return super().do_GET()

        def do_POST(self):
            path = self.path.partition("?")[0]
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                return self.send_json({"error": "요청이 너무 큽니다"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("JSON 객체가 아닙니다")
            except ValueError:
                return self.send_json({"error": "JSON 형식이 아닙니다"}, HTTPStatus.BAD_REQUEST)
            if path == "/api/login":
                user = app.user_for(str(body.get("code") or ""))
                if user is None:
                    return self.send_json({"error": "코드를 확인해 주세요"}, HTTPStatus.UNAUTHORIZED)
                return self.send_json({"ok": True}, cookie=app.cookie(user))
            user = app.user_of(self.headers.get("Cookie"))
            if user is None:
                return self.send_json({"error": "로그인이 필요합니다"}, HTTPStatus.UNAUTHORIZED)
            if path != "/api/chat":
                return self.send_json({"error": "없는 경로입니다"}, HTTPStatus.NOT_FOUND)
            try:
                return self.send_json(app.chat(user, body))
            except (ConditionError, ValueError) as error:
                return self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            except Exception as error:      # a turn must never take the server down; the text is safe to show
                return self.send_json({"error": f"답을 만들지 못했습니다: {type(error).__name__}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return Handler


def serve(app: App, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), handler_for(app))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    read_env(ROOT / ".env")
    try:
        llm = llm_module.from_env()
    except llm_module.LLMError as error:
        llm = None
        print(f"LLM 없이 시작합니다(채팅 창은 데모 방식으로 동작): {error}")
    app = App(Path(os.environ.get("PAYLOAD_DIR") or DEFAULT_DIR), Path(os.environ.get("CHAT_LOG") or ROOT / "agent" / "chat_log.sqlite"),
              llm, os.environ.get("INVITE_CODES", "").split(","), os.environ.get("SESSION_SECRET", ""))
    if not app.codes:
        print("INVITE_CODES가 없어 로그인 없이 엽니다. 외부에 공개하는 서버에서는 반드시 설정하세요.")
    print(f"http://{args.host}:{args.port}  (LLM: {getattr(llm, 'name', '없음')})")
    serve(app, args.host, args.port).serve_forever()


if __name__ == "__main__":
    main()
