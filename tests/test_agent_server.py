"""The web server end to end on a temporary site: login, a chat turn, the stored record, and what is refused."""
import contextlib
import json
import sqlite3
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path

from agent.llm import LLMError
from agent.payload import ANALYSIS_PREFIX, MODEL_PREFIX
from agent.server import App, serve
from tests.test_agent_orchestrator import Scripted, read
from tests.test_agent_tools import one_item


class Site:
    """A running server over a one-item site. `call` returns (status, JSON or text, Set-Cookie)."""

    def __init__(self, llm=None, codes=(), **settings):
        self.folder = tempfile.TemporaryDirectory()
        root, source = Path(self.folder.name), one_item()
        (root / "model-data.js").write_text(MODEL_PREFIX + json.dumps(source.model, ensure_ascii=False) + ";\n", encoding="utf-8")
        (root / "analysis-data.js").write_text(ANALYSIS_PREFIX + json.dumps(source.analysis, ensure_ascii=False) + ";\n", encoding="utf-8")
        (root / "index.html").write_text("<h1>dashboard</h1>", encoding="utf-8")
        self.database = root / "log.sqlite"
        self.app = App(root, self.database, llm, codes, "test-secret", login_delay=0, **settings)
        self.server = serve(self.app, port=0)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def call(self, path, body=None, cookie=None):
        request = urllib.request.Request(self.url + path, method="POST" if body is not None else "GET",
                                         data=None if body is None else json.dumps(body).encode("utf-8"),
                                         headers={"Cookie": cookie} if cookie else {})
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                status, text, set_cookie = response.status, response.read().decode("utf-8"), response.headers.get("Set-Cookie")
        except urllib.error.HTTPError as error:
            status, text, set_cookie = error.code, error.read().decode("utf-8"), None
        return status, (json.loads(text) if text.startswith("{") else text), set_cookie

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.folder.cleanup()


def test_open_server_answers_a_turn_and_keeps_the_record():
    site = Site(Scripted(read(item_query="초코 쿠키"), LLMError("off"), read("change", stock=160), LLMError("off")))
    try:
        assert site.call("/healthz")[1] == {"ok": True} and site.call("/index.html")[1] == "<h1>dashboard</h1>"
        meta = site.call("/api/meta")[1]
        assert meta["llm"] and not meta["login"] and meta["data_version"].startswith("2025-12-01")
        status, first, _ = site.call("/api/chat", {"message": "초코 쿠키 혜택 뭐로 할까?"})
        assert status == 200 and first["type"] == "answer" and first["answer"]["fallback"] and "log" not in first and "verdict" not in first
        assert first["condition"]["item_id"] == "000001" and first["answer"]["table"][4]["rank"] == 1
        second = site.call("/api/chat", {"message": "재고 160개면?", "conversation_id": first["conversation_id"]})[1]
        assert second["conversation_id"] == first["conversation_id"] and second["condition"]["constraints"]["stock"] == 160
        assert "제약 위반(재고)" in second["answer"]["table"][4]["badges"]
        # The second question is read with the first turn in view: its question and verdict labels, no numbers.
        recent = json.loads(site.app.llm.seen[2])["recent"]
        assert recent == [{"question": "초코 쿠키 혜택 뭐로 할까?", "intent": "compare", "best": "2+1", "second": "기타 N+M",
                           "certainty": "차이 불확실"}]
        assert site.call("/api/feedback", {"turn_id": first["turn_id"], "helpful": False})[1] == {"ok": True}
        assert site.call("/api/feedback", {"turn_id": 999, "helpful": True})[0] == 400
        assert site.call("/api/feedback", {"turn_id": first["turn_id"], "helpful": "no"})[0] == 400
        with contextlib.closing(sqlite3.connect(site.database)) as db:
            rows = db.execute("select question, kind, data_version, log, feedback from turns order by id").fetchall()
        assert [row[0] for row in rows] == ["초코 쿠키 혜택 뭐로 할까?", "재고 160개면?"] and rows[0][2] == meta["data_version"]
        assert json.loads(rows[0][3])["tool_calls"][0]["tool"] == "find_item" and "timings" in json.loads(rows[0][3])
        assert [row[4] for row in rows] == [0, None]
    finally:
        site.close()


def test_screen_changes_are_applied_and_bad_requests_are_refused():
    site = Site(Scripted(read(), LLMError("off")))
    try:
        out = site.call("/api/chat", {"message": "비교해줘", "screen": {"item_id": "000001", "constraints": {"budget": 20000}}})[1]
        assert out["type"] == "answer" and out["condition"]["source"]["budget"] == "화면 입력"
        assert "제약 위반(예산)" in out["answer"]["table"][4]["badges"]
        assert site.call("/api/chat", {"message": "x", "screen": {"constraints": {"stock": -5}}})[0] == 400
        assert site.call("/api/chat", {"message": "  "})[0] == 400
        assert site.call("/api/chat", {"message": "x", "screen": {"unknown": 1}})[0] == 400
        assert site.call("/api/nothing", {})[0] == 404
    finally:
        site.close()


def test_login_is_required_when_invite_codes_are_set():
    site = Site(None, codes=["md-one", " md-two "])
    try:
        assert "초대 코드" in site.call("/index.html")[1] and "dashboard" not in site.call("/model-data.js")[1]
        assert site.call("/api/meta")[0] == 401 and site.call("/api/chat", {"message": "x"})[0] == 401
        assert site.call("/api/login", {"code": "wrong"})[0] == 401
        status, _, cookie = site.call("/api/login", {"code": "md-two"})
        session = cookie.split(";")[0]
        assert status == 200 and "HttpOnly" in cookie and "Secure" not in cookie
        request = urllib.request.Request(site.url + "/api/login", data=b'{"code": "md-two"}', method="POST",
                                         headers={"X-Forwarded-Proto": "https"})
        with urllib.request.urlopen(request, timeout=10) as response:
            assert "; Secure" in response.headers.get("Set-Cookie")       # behind an HTTPS proxy
        assert site.call("/index.html", cookie=session)[1] == "<h1>dashboard</h1>"
        assert site.call("/api/meta", cookie=session)[1]["login"] and not site.call("/api/meta", cookie=session)[1]["llm"]
        assert site.call("/api/meta", cookie=session[:-3] + "abc")[0] == 401
        other = site.call("/api/login", {"code": "md-one"})[2].split(";")[0]
        mine = site.call("/api/chat", {"message": "x"}, cookie=session)[1]        # no LLM: the turn reports it cannot read
        assert mine["type"] == "error"
        # Another user's conversation id starts a new conversation instead of opening this one.
        theirs = site.call("/api/chat", {"message": "x", "conversation_id": mine["conversation_id"]}, cookie=other)[1]
        assert theirs["conversation_id"] != mine["conversation_id"]
    finally:
        site.close()
