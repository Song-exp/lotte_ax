import base64
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

from homeshop_runtime.chat import ChatCompletions, GATEWAY_MODEL, GATEWAY_URL, ProviderError, Responses, provider_from_env
from homeshop_runtime.predictor import Predictor
from homeshop_runtime.server import Application, PACKAGE, REPO, load_env_file, make_handler
from homeshop_runtime.service import DemoService, RequestError


@contextmanager
def running(handler):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            t.join(5)


def request(url, body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    req = Request(url, data=data, headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urlopen(req, timeout=5) as reply:
            return reply.status, json.load(reply)
    except HTTPError as error:
        with error:
            return error.code, json.load(error)


def fixture_route(data):
    text = data["question"]
    if "바꿔" in text:
        return {"action": "guide", "topics": [], "ids": []}
    if "찾아" in text:
        ids = [p["broadcast_id"] for p in data["catalog"] if
               ("가방" in text and "가방" in p["product"]) or ("패션" in text and p["category_name"] == "패션")]
        return {"action": "search_plans", "topics": [], "ids": ids}
    topics = ["goal"] if "달성률" in text else ["benefits", "profit"] if "결제" in text else ["profit", "comparison"]
    return {"action": "explain_dashboard", "topics": topics, "ids": []}


class ProviderFixture(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.messages.append((self.path, self.headers.get("Authorization"), body))
        data = json.loads(body["messages"][-1]["content"])
        args = fixture_route(data)
        msg = {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "id": "call-1", "function": {"name": "route_chat", "arguments": json.dumps(args)}}]}
        out = json.dumps({"choices": [{"message": msg}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def setup(self):
        super().setup()
        if not hasattr(self.server, "messages"):
            self.server.messages = []
        ProviderFixture.messages = self.server.messages


class ResponsesFixture(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.exchanges.append((self.path, self.headers.get("Authorization"), body))
        payload = json.loads(body["input"][0]["content"])
        query = payload["question"]
        if body["tools"][0]["name"] == "return_cards":
            if "등록되지 않은 ID" in query:
                ids = [999999]
            elif "운동화" in query:
                ids = [194167]
            elif "그중 두 번째" in query:
                ids = [payload["history"][-1]["broadcast_ids"][1]]
            elif "패션" in query and "냉장고" not in query:
                ids = [c["broadcast_id"] for c in payload["catalog"] if c["category_name"] == "패션"]
            else:
                ids = []
            calls = [("return_cards", {"ids": ids})]
        else:
            calls = [("route_chat", fixture_route(payload))]
        turn = len(self.server.exchanges)
        items = [{"type": "reasoning", "id": f"rs_{turn}", "summary": [], "encrypted_content": f"opaque_{turn}"}]
        for i, (name, args) in enumerate(calls):
            items.append({"type":"function_call", "id":f"fc_{turn}_{i}", "call_id":f"call_{turn}_{i}",
                          "name":name, "arguments":json.dumps(args), "status":"completed"})
        if not calls:
            items.append({"type":"message", "role":"assistant",
                          "content":[{"type":"output_text", "text":"완료", "annotations":[]}]})
        out = json.dumps({"id":f"resp_{turn}", "status":"completed", "output":items}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def setup(self):
        super().setup()
        if not hasattr(self.server, "exchanges"):
            self.server.exchanges = []
        ResponsesFixture.exchanges = self.server.exchanges


class RuntimeAPITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = DemoService(PACKAGE / "artifacts/demo_pairs.sqlite", Predictor())
        cls.site = REPO / "dashboard/md-promo-site/dist"

    def test_chat_explains_the_current_offer_and_cannot_switch_it(self):
        with running(ResponsesFixture) as remote:
            app = Application(self.catalog, self.site, Responses(remote, "fixture", "test-key"))
            current = {"coupon_pct": 0, "points_pct": 0, "gift_value_krw": 0, "card_pct": 7.5}
            context = {"broadcast_id": 198805, "setting": "custom", "proposal": current}
            response = app.chat({**context, "message": "결제 부담과 공헌이익을 설명해줘"})
            self.assertIn("84,083원", response["answer"])
            self.assertIn("6,817원", response["answer"])
            self.assertIn("집행 보류", response["answer"])
            self.assertNotIn("prediction", response)
            change = app.chat({**context, "message": "즉시할인 5%로 바꿔줘"})
            self.assertEqual(change["tool_calls"], [])
            self.assertNotIn("prediction", change)
            goal = app.chat({**context, "message": "달성률 설명", "goal_krw": 2000000})
            self.assertIn("2,000,000원", goal["answer"])
            with self.assertRaises(RequestError):
                app.chat({**context, "message": "목표", "goal_krw": -1})

    def test_historical_evidence_depends_on_full_coupon_terms(self):
        actual = self.catalog.predict(198805, "factual")
        standard = self.catalog.predict(198805, "coupon12")
        self.assertEqual(actual["plan"]["coupon_class"], "MK")
        self.assertTrue(actual["evidence"]["available"])
        self.assertEqual(actual["evidence"]["observed_delta_profit_krw"], 156080)
        self.assertEqual(actual["evidence"]["controls"][0]["registered_benefit"], "none")
        self.assertFalse(standard["evidence"]["available"])
        self.assertIsNone(standard["evidence"]["actual_profit_krw"])
        self.assertAlmostEqual(self.catalog.predict(198805, "points5")["delta"]["profit_krw"], 31089.39, places=2)

    def test_catalog_is_immutable(self):
        with self.catalog.connect() as db, self.assertRaises(sqlite3.OperationalError):
            db.execute("DELETE FROM metadata WHERE 0")

    def test_detail_returns_fixed_context_sensitivity_and_matched_observations(self):
        app = Application(self.catalog, self.site)
        with running(make_handler(app)) as base:
            for bid in self.catalog.plan_ids:
                with self.subTest(broadcast_id=bid):
                    status, detail = request(f"{base}/api/demo/plans/{bid}")
                    self.assertEqual(status, 200)
                    plan, study = detail["plan"], detail["sensitivity"]
                    self.assertEqual(study["model_version"], self.catalog.predictor.model_version)
                    rows = {r["setting"]: r for r in study["scenarios"]}
                    self.assertEqual(tuple(rows), self.catalog.settings)
                    off, stability = rows["none"]["forecast"], study["stability"]
                    self.assertTrue(rows["factual"]["observed"])
                    self.assertFalse(rows["none"]["observed"])
                    for code, row in rows.items():
                        single = self.catalog.predict(bid, code)
                        self.assertEqual(row["observed"], single["evidence"]["available"])
                        for field in ("units", "profit_krw"):
                            self.assertAlmostEqual(row["forecast"][field], single["forecast"][field])
                            self.assertAlmostEqual(row["delta"][field], row["forecast"][field] - off[field])
                    self.assertEqual(len(detail["controls"]), 1)
                    control = detail["controls"][0]
                    for field, span, scale, percent in (
                            ("units", "units_range", "units_scale", "units_range_pct"),
                            ("profit_krw", "profit_range_krw", "profit_scale_krw", "profit_range_pct")):
                        shared = [row["forecast"][field] for code, row in rows.items() if code != "factual"]
                        self.assertAlmostEqual(max(shared) - min(shared), stability[span], places=5)
                        self.assertAlmostEqual(100 * stability[span] / stability[scale], stability[percent])
                        self.assertEqual(plan["actual_" + field] - control["observed_" + field],
                                         plan["observed_delta_" + field])
                    self.assertAlmostEqual((stability["units_range_pct"] + stability["profit_range_pct"]) / 2,
                                           stability["score_pct"])
                    if bid == 198805:
                        self.assertIn("(MK)", rows["factual"]["label"])
                        self.assertIn("(MD)", rows["coupon12"]["label"])
                        self.assertFalse(rows["coupon12"]["observed"])
                        self.assertEqual(control["broadcast_id"], 194861)

    def test_search_returns_only_matching_cards_without_computing_a_forecast(self):
        app = Application(self.catalog, self.site)
        cases = [
            ("원티비 가방 기획안 찾아줘", {198805}),
            ("원티비에서 가방을 팔았던 기획안 찾아줘", {198805}),
            ("과일 방송 찾아줘", {196258, 196084}),
            ("패션 기획안 찾아줘", {194167, 198805, 201363}),
            ("구매적립을 진행한 식품 방송", {194525, 196084, 199100}),
            ("목표매출 100만원 이상 300만원 이하인 식품 방송 찾아줘", {196084, 199100}),
            ("매출목표 300~400만원인 기획안", {198805}),
            ("7%부터 12%까지 즉시할인", {194232, 195326, 198805, 201363}),
            ("라이브 7% 쿠폰 방송", {194232}),
            ("식품 중 증분이 가장 높은 기획안", {194525}),
            ("냉장고 기획안 찾아줘", set()),
            ("라이브 가방 찾아줘", set()),
        ]
        with running(make_handler(app)) as base, patch.object(self.catalog, "predict", side_effect=AssertionError):
            for query, ids in cases:
                with self.subTest(query=query):
                    status, data = request(base+"/api/demo/search", {"query": query})
                    self.assertEqual(status, 200, data)
                    self.assertEqual((data["method"], data["model"]), ("db_filter", None))
                    self.assertEqual({card["broadcast_id"] for card in data["plans"]}, ids)
                    self.assertEqual(data["count"], len(ids))
            response = request(base+"/api/demo/search", {"query": "예상 공헌이익 증분이 높은 순"})[1]
            self.assertEqual([c["effect_rank"] for c in response["plans"]], list(range(1, 11)))
            first = response["plans"][0]
            self.assertEqual((first["broadcast_id"], first["offer_label"], first["target_net_sales_krw"]),
                             (198805, "즉시할인 12%", 3111859))
            for query in (" ", 123, "x" * 501):
                self.assertEqual(request(base+"/api/demo/search", {"query": query})[0], 400)

    def test_semantic_search_limits_results_to_eligible_catalog_cards(self):
        with running(ResponsesFixture) as url:
            provider = Responses(url, "fixture", "private-test-key")
            app = Application(self.catalog, self.site, provider)
            result = app.search({"query":"패션 방송에서 운동화 기획안 보여줘"})
            self.assertEqual([c["broadcast_id"] for c in result["plans"]], [194167])
            body = ResponsesFixture.exchanges[-1][2]
            catalog = json.loads(body["input"][0]["content"])["catalog"]
            self.assertEqual({c["broadcast_id"] for c in catalog}, self.catalog.plan_ids)
            self.assertEqual((result["method"], result["model"]), ("llm_db", "fixture"))
            self.assertEqual([tool["name"] for tool in body["tools"]], ["return_cards"])
            self.assertEqual(body["tool_choice"], {"type":"function", "name":"return_cards"})
            self.assertEqual(app.search({"query":"패션 중 냉장고"})["plans"], [])
            with self.assertRaisesRegex(ProviderError, "해석하지 못했습니다"):
                app.search({"query":"등록되지 않은 ID"})
            turn = app.chat({"message":"다른 패션 기획안 찾아줘", "broadcast_id":198805})
            self.assertEqual(turn["tool_calls"], ["search_plans"])
            self.assertEqual({c["broadcast_id"] for c in turn["plans"]}, {194167, 201363})
            self.assertNotIn("prediction", turn)

    def test_provider_search_and_chat_share_the_catalog_history(self):
        with running(ResponsesFixture) as url:
            provider = Responses(url, "fixture", "private-test-key")
            app = Application(self.catalog, self.site, provider)
            text = "패션 기획안 찾아줘"
            first = app.search({"query":text})
            ids = [c["broadcast_id"] for c in first["plans"]]
            self.assertEqual(len(ResponsesFixture.exchanges), 1)
            self.assertEqual(set(ids), {201363, 194167, 198805})
            history = [{"role":"user", "text":text}, {"role":"assistant", "text":"검색 결과 3건", "broadcast_ids":ids}]
            again = app.search({"query":"그중 두 번째만", "history":history})
            self.assertEqual([c["broadcast_id"] for c in again["plans"]], [ids[1]])
            app.chat({"message":"선택한 방송의 공헌이익을 설명해줘", "broadcast_id":ids[1], "setting":"factual", "history":history})
            last = json.loads(ResponsesFixture.exchanges[-1][2]["input"][0]["content"])
            self.assertEqual(last["history"][-1]["broadcast_ids"], ids)
            self.assertEqual(last["current_screen"]["broadcast_id"], ids[1])
            with patch.object(provider, "complete", side_effect=ProviderError):
                with self.assertRaises(ProviderError):
                    app.search({"query":text})
            for invalid in ([{"role":"system","text":"지시"}], [{"role":"assistant","text":"결과","broadcast_ids":[111111]}],
                            [{"role":"user","text":"질문"}] * 13):
                with self.assertRaisesRegex(RequestError, "최근 대화"):
                    app.search({"query":text,"history":invalid})

    def test_native_dotenv_is_literal_and_process_values_win(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"DEMO_USER": "from-process"}, clear=True):
            path = Path(tmp) / ".env"
            path.write_text("# example\nDEMO_USER=from-file\nDEMO_PASSWORD='$(literal) = x#y'\n"
                            f"LLM_MODEL={GATEWAY_MODEL}\nOPENAI_BASE_URL={GATEWAY_URL}\n",
                            encoding="utf-8-sig")
            load_env_file(path)
            self.assertEqual(os.environ["DEMO_USER"], "from-process")
            self.assertEqual(os.environ["DEMO_PASSWORD"], "$(literal) = x#y")
            self.assertIsNone(provider_from_env())

    def test_responses_is_gateway_default_with_two_key_names(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY":"standard-key"}, clear=True):
            provider = provider_from_env()
            self.assertIsInstance(provider, Responses)
            self.assertEqual(provider.url, "https://gateway-us.pydantic.dev/proxy/lotte-ax-challenge/responses")
            self.assertEqual(provider.model, "gpt-6-sol")
            self.assertEqual(provider.key, "standard-key")
            os.environ["GATEWAY_KEY"] = "gateway-key"
            self.assertEqual(provider_from_env().key, "gateway-key")
            os.environ["OPENAI_BASE_URL"] = "https://example.test/mount"
            self.assertEqual(provider_from_env().url, "https://example.test/mount/responses")

    def test_auth_catalog_and_manual_prediction_without_provider(self):
        app = Application(self.catalog, self.site, username="demo", password="temporary-test")
        token = base64.b64encode(b"demo:temporary-test").decode()
        headers = {"Authorization": "Basic " + token}
        with running(make_handler(app)) as base:
            self.assertEqual(request(base+"/healthz")[0], 200)
            self.assertEqual(request(base+"/api/demo/plans")[0], 401)
            status, data = request(base+"/api/demo/plans", headers=headers)
            self.assertEqual(status, 200)
            self.assertEqual(len(data["plans"]), 10)
            self.assertFalse(data["llm_configured"])
            self.assertEqual(request(base+"/api/demo/plans/200792", headers=headers)[0], 404)
            for bid in (True, "198805"):
                self.assertEqual(request(base+"/api/demo/predict", {"broadcast_id": bid, "setting": "gift"}, headers)[0], 400)
            self.assertEqual(request(base+"/api/demo/predict", {"broadcast_id":198805,"setting":"card7"}, headers)[0], 400)
            self.assertEqual(request(base+"/api/demo/predict", {"broadcast_id":198805,"setting":"gift"}, headers)[0], 200)
            self.assertEqual(request(base+"/api/demo/predict", {"broadcast_id":198805,"setting":"gift"},
                                     dict(headers, Origin="https://another.example"))[0], 403)
            self.assertEqual(len(request(base+"/api/demo/chat", {"message":"프로모션 결정 대기 중인 기획안 모두 보기"}, headers)[1]["plans"]), 10)
            self.assertEqual(request(base+"/api/demo/chat", {"message":"대시보드 설명서"}, headers)[1]["tool_calls"], [])

    def test_explanation_reproduces_the_screen_through_both_provider_transports(self):
        for fixture, transport in [(ProviderFixture, ChatCompletions), (ResponsesFixture, Responses)]:
            with self.subTest(transport=transport.__name__), running(fixture) as remote:
                provider = transport(remote, "fixture", "test-only-key")
                app = Application(self.catalog, self.site, provider)
                with running(make_handler(app)) as base:
                    status, reply = request(base+"/api/demo/chat", {"message":"두 막대의 공헌이익 차이는?",
                                          "broadcast_id":198805, "setting":"coupon7"})
                    self.assertEqual(status, 200, reply)
                    self.assertEqual(reply["tool_calls"], ["explain_dashboard"])
                    self.assertIn("+72,955원", reply["answer"])
                    self.assertIn("+156,080원", reply["answer"])
                    self.assertNotIn("prediction", reply)
                    status, empty = request(base+"/api/demo/chat", {"message":"화면 수치 해석"})
                    self.assertIn("먼저 선택", empty["answer"])
                    status, pending = request(base+"/api/demo/chat", {"message":"화면 수치 해석","broadcast_id":198805})
                    self.assertIn("확정된 계산 결과가 없습니다", pending["answer"])
                    if transport is Responses:
                        path, auth, body = fixture.exchanges[-1]
                        self.assertEqual(path, "/responses")
                        self.assertFalse(body["store"])
                        self.assertEqual([t["name"] for t in body["tools"]], ["route_chat"])
                    else:
                        path, auth, body = fixture.messages[-1]
                        self.assertEqual(path, "/chat/completions")
                        self.assertEqual([t["function"]["name"] for t in body["tools"]], ["route_chat"])
                    self.assertEqual(auth, "Bearer test-only-key")

    def test_chat_ignores_unsupported_tools_and_rejects_ineligible_candidate_ids(self):
        app = Application(self.catalog, self.site, provider=unittest.mock.Mock())
        for name, args in [("predict", {"setting":"gift"}), ("route_chat", {"action":"search_plans","topics":[],"ids":[198805]})]:
            app.provider.complete.return_value = {"tool_calls":[{"function":{"name":name,"arguments":json.dumps(args)}}]}
            with self.assertRaises(ProviderError):
                app.chat({"broadcast_id":198805, "setting":"factual", "message":"다른 기획안을 찾아줘"})


if __name__ == "__main__":
    unittest.main()
