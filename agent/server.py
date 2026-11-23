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
from agent.orchestrator import run_turn, word_turn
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
    answer text, verdict text, log text not null, seconds real not null, feedback integer);
"""


def read_env(path: Path) -> None:
    """KEY=VALUE lines of a .env file into the environment, without overriding what is already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        name, mark, value = line.partition("=")
        if mark and name.strip() and not name.lstrip().startswith("#"):
            os.environ.setdefault(name.strip(), value.strip())


class Limiter:
    """At most `limit` events per `seconds` for each key, kept in memory (one process serves everyone)."""

    def __init__(self, limit: int, seconds: float):
        self.limit, self.seconds, self.events, self.lock = limit, seconds, {}, threading.Lock()

    def _recent(self, key: str) -> list:
        now = time.monotonic()
        kept = self.events[key] = [at for at in self.events.get(key, ()) if now - at < self.seconds]
        return kept

    def blocked(self, key: str) -> bool:
        with self.lock:
            return len(self._recent(key)) >= self.limit

    def add(self, key: str) -> bool:
        """Records one event. False when the key was already at its limit (the event is not recorded)."""
        with self.lock:
            kept = self._recent(key)
            if len(kept) >= self.limit:
                return False
            kept.append(time.monotonic())
            return True


class App:
    def __init__(self, site: Path, database: Path, llm=None, invite_codes=(), secret: str = "", compose: str = "always",
                 chat_per_minute: int = 20, login_delay: float = 1.0):
        self.site, self.database, self.llm, self.compose = Path(site), Path(database), llm, compose
        # Five wrong codes from one address lock its logins for ten minutes; each user gets a per-minute chat allowance.
        self.login_failures, self.chat_limit, self.login_delay = Limiter(5, 600), Limiter(chat_per_minute, 60), login_delay
        self.codes = {code.strip() for code in invite_codes if code.strip()}
        self.secret = (secret or uuid.uuid4().hex).encode("utf-8")
        self.lock = threading.Lock()
        with self.connect() as db:
            db.executescript(TABLES)
            with contextlib.suppress(sqlite3.OperationalError):     # a record file from before the feedback column
                db.execute("alter table turns add column feedback integer")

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
    def history(self, conversation: str) -> list[dict]:
        """The last two turns as labels only (question, intent, ranks, certainty): what "that one" can refer to."""
        with self.connect() as db:
            rows = db.execute("select question, intent, verdict from turns where conversation_id = ? order by id desc limit 2",
                              (conversation,)).fetchall()
        recent = []
        for question, intent, verdict in reversed(rows):
            verdict = json.loads(verdict) if verdict else None
            recent.append({"question": question, "intent": intent, "best": verdict and verdict["best_name"],
                           "second": verdict and verdict["second_name"], "certainty": verdict and verdict["certainty"]})
        return recent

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
        reply = run_turn(message, condition, self.llm, load(self.site), self.history(conversation) if row else [], self.compose)
        seconds = time.time() - started
        log = reply.pop("log")
        with self.lock, self.connect() as db:
            db.execute("update conversations set condition = ? where id = ?",
                       (json.dumps(reply["condition"], ensure_ascii=False), conversation))
            turn_id = db.execute("insert into turns (conversation_id, at, question, kind, intent, condition, data_version, answer, verdict, log, seconds)"
                       " values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                       (conversation, started, message, reply["type"], reply.get("intent"),
                        json.dumps(reply["condition"], ensure_ascii=False), reply["data_version"],
                        json.dumps(reply.get("answer"), ensure_ascii=False), json.dumps(reply.get("verdict"), ensure_ascii=False),
                        json.dumps(log, ensure_ascii=False), seconds)).lastrowid
        reply.pop("verdict", None)
        return {"conversation_id": conversation, "turn_id": turn_id, **reply}

    def wording(self, user: str, body: dict) -> dict:
        """The LLM wording for an answer that was first sent from the fixed template (COMPOSE=later)."""
        turn_id = body.get("turn_id")
        with self.connect() as db:
            row = db.execute("select t.question, t.intent, t.condition, t.data_version, t.answer from turns t"
                             " join conversations c on c.id = t.conversation_id where t.id = ? and c.user = ?",
                             (turn_id, user)).fetchone()
        if row is None:
            raise ValueError("해당하는 답변이 없습니다")
        payload = load(self.site)
        if self.llm is None or row[3] != payload.data_version:      # the data changed since: the table shown is stale too
            return {"wording": None}
        wording = word_turn(row[0], json.loads(row[2]), row[1], self.llm, payload)
        if wording:
            with self.lock, self.connect() as db:
                db.execute("update turns set answer = ? where id = ?",
                           (json.dumps({**json.loads(row[4]), **wording}, ensure_ascii=False), turn_id))
        return {"wording": wording}

    def feedback(self, user: str, body: dict) -> dict:
        """Whether an answer helped, kept with the turn so the unhelpful ones can seed the next evaluation set."""
        helpful, turn_id = body.get("helpful"), body.get("turn_id")
        if not isinstance(helpful, bool) or not isinstance(turn_id, int) or isinstance(turn_id, bool):
            raise ValueError("turn_id와 helpful(true 또는 false)이 필요합니다")
        with self.lock, self.connect() as db:
            done = db.execute("update turns set feedback = ? where id = ? and conversation_id in"
                              " (select id from conversations where user = ?)", (int(helpful), turn_id, user)).rowcount
        if not done:
            raise ValueError("해당하는 답변이 없습니다")
        return {"ok": True}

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
                # Behind an HTTPS proxy or load balancer the cookie must never travel over plain HTTP.
                secure = "; Secure" if self.headers.get("X-Forwarded-Proto", "").lower() == "https" else ""
                self.send_header("Set-Cookie", f"session={cookie}; Path=/; HttpOnly; SameSite=Lax{secure}")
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
            client = self.headers.get("X-Forwarded-For", "").split(",")[0].strip() or self.client_address[0]
            if path == "/api/login":
                if app.login_failures.blocked(client):
                    return self.send_json({"error": "로그인 시도가 많습니다. 10분 뒤 다시 시도해 주세요"}, HTTPStatus.TOO_MANY_REQUESTS)
                user = app.user_for(str(body.get("code") or ""))
                if user is None:
                    app.login_failures.add(client)
                    time.sleep(app.login_delay)
                    return self.send_json({"error": "코드를 확인해 주세요"}, HTTPStatus.UNAUTHORIZED)
                return self.send_json({"ok": True}, cookie=app.cookie(user))
            user = app.user_of(self.headers.get("Cookie"))
            if user is None:
                return self.send_json({"error": "로그인이 필요합니다"}, HTTPStatus.UNAUTHORIZED)
            action = {"/api/chat": app.chat, "/api/feedback": app.feedback, "/api/wording": app.wording}.get(path)
            if action is None:
                return self.send_json({"error": "없는 경로입니다"}, HTTPStatus.NOT_FOUND)
            if path != "/api/feedback" and not app.chat_limit.add(user):      # both of these call the LLM
                return self.send_json({"error": "질문이 많습니다. 잠시 뒤 다시 시도해 주세요"}, HTTPStatus.TOO_MANY_REQUESTS)
            try:
                return self.send_json(action(user, body))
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
              llm, os.environ.get("INVITE_CODES", "").split(","), os.environ.get("SESSION_SECRET", ""),
              os.environ.get("COMPOSE", "").strip() or "always", int(os.environ.get("CHAT_PER_MINUTE") or 20))
    if not app.codes:
        print("INVITE_CODES가 없어 로그인 없이 엽니다. 외부에 공개하는 서버에서는 반드시 설정하세요.")
    print(f"http://{args.host}:{args.port}  (LLM: {getattr(llm, 'name', '없음')})")
    serve(app, args.host, args.port).serve_forever()


if __name__ == "__main__":
    main()
