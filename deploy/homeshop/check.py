"""Check a running deployment, or start a temporary copy for a self-contained smoke test."""
import argparse
import base64
from contextlib import contextmanager
import json
from math import isclose
import os
from pathlib import Path
import sys
from threading import Thread
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from homeshop_runtime.server import ThreadingHTTPServer, create_app, load_env_file, make_handler


@contextmanager
def endpoint(args):
    if not args.self_test:
        yield args.url.rstrip("/")
        return
    app = create_app()
    with ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app)) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            worker.join()


def check(base, live_llm):
    headers = {"Content-Type": "application/json"}
    if os.getenv("DEMO_USER"):
        login = f'{os.environ["DEMO_USER"]}:{os.environ["DEMO_PASSWORD"]}'.encode()
        headers["Authorization"] = "Basic " + base64.b64encode(login).decode()

    def request(path, payload=None, json_result=True):
        body = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
        with urlopen(Request(base + path, data=body, headers=headers), timeout=150 if path.endswith("/chat") else 10) as reply:
            return json.load(reply) if json_result else reply.read().decode()

    health = request("/healthz")
    catalog = request("/api/demo/plans")
    if not health["ok"] or health["plan_count"] != 10 or len(catalog["plans"]) != 10:
        raise RuntimeError("Ten-plan catalog unavailable")
    if "live-planning.js" not in request("/?mode=live", json_result=False):
        raise RuntimeError("Dashboard does not include the live planning controls")
    if live_llm or not catalog["llm_configured"]:
        search = request("/api/demo/search", {"query": "원티비에서 가방을 팔았던 기획안 찾아줘"})
        expected_method = "llm_db" if catalog["llm_configured"] else "db_filter"
        if search.get("method") != expected_method or [(p["broadcast_id"], p["target_net_sales_krw"]) for p in search["plans"]] != [(198805, 3111859)]:
            raise RuntimeError("Search did not return the matching broadcast card and original target")
    request("/model-architecture.html", json_result=False)
    total = 0
    for summary in catalog["plans"]:
        bid = summary["broadcast_id"]
        detail = request(f"/api/demo/plans/{bid}")
        if len(detail["controls"]) != 1 or detail["plan"]["target_net_sales_krw"] <= 0:
            raise RuntimeError(f"Missing comparison or original goal for broadcast {bid}")
        if len(detail["sensitivity"]["scenarios"]) != 11:
            raise RuntimeError(f"Missing sensitivity benchmarks for broadcast {bid}")
        scenarios = detail["sensitivity"]["scenarios"]
        recommended = next(s for s in scenarios if s["setting"] == detail["recommended_setting"])
        if recommended["delta"]["profit_krw"] != max(s["delta"]["profit_krw"] for s in scenarios):
            raise RuntimeError(f"Recommendation differs from modeled profit ranking for {bid}")
        for setting in detail["settings"]:
            result = request("/api/demo/predict", {"broadcast_id": bid, "setting": setting["setting"]})
            for field in ("units", "profit_krw"):
                diff = result["forecast"][field] - result["baseline"][field]
                if not isclose(result["delta"][field], diff, abs_tol=1e-6):
                    raise RuntimeError(f"Incorrect model delta for {bid} / {setting['setting']}")
            if setting["setting"] == "factual" and not result["evidence"]["available"]:
                raise RuntimeError(f"Missing factual matched evidence for {bid}")
            total += 1
    if total != 110:
        raise RuntimeError(f"Expected 110 broadcasts/settings, got {total}")
    sample = request("/api/demo/predict", {"broadcast_id": 198805, "setting": "points5"})
    if round(sample["delta"]["profit_krw"]) != 31089 or sample["plan"]["target_net_sales_krw"] != 3111859:
        raise RuntimeError("The reference broadcast does not reproduce its adopted forecast")
    eight = request("/api/demo/predict", {"broadcast_id": 198805, "proposal": {
        "coupon_pct": 8, "points_pct": 0, "gift_value_krw": 0, "card_pct": 0, "terms_basis": "factual"}})
    pair = eight.get("comparable") or {}
    if (eight["evidence"]["available"] or round(eight["delta"]["profit_krw"]) != 72955
            or not isclose(eight["delta"]["units"], 4.95, abs_tol=0.005) or pair.get("control_id") != 194861
            or pair.get("rate_gap_pp") != 4 or pair.get("observed_delta") != {"units": 13, "profit_krw": 156080}):
        raise RuntimeError("The 8% estimate or its observed 12% reference is incorrect")
    proposal = {"coupon_pct": 0, "points_pct": 0, "gift_value_krw": 0, "card_pct": 7.5, "terms_basis": "factual"}
    card = request("/api/demo/predict", {"broadcast_id": 198805, "proposal": proposal})
    if (card["economics"]["cash_pay_krw"] != 84083 or card["economics"]["total_face_benefit_krw"] != 6817
            or card["forecast"]["profit_krw"] is not None):
        raise RuntimeError("Card-only economics or model coverage differs")
    print(f'OK | 10 pairs | {total} forecasts | single offers and recommended settings | {health["model_version"]} | LLM configured: {catalog["llm_configured"]}')
    if live_llm:
        if not catalog["llm_configured"]:
            raise RuntimeError("Configure the LLM on the server and restart it before running --live-llm")
        turn = request("/api/demo/chat", {"message": "이 화면의 카드 결제 부담과 공헌이익을 설명해줘.",
                                          "broadcast_id": 198805, "setting": "custom", "proposal": proposal})
        if (turn.get("tool_calls") != ["explain_dashboard"] or "84,083원" not in turn["answer"]
                or "prediction" in turn):
            raise RuntimeError("Chat did not explain the visible card terms")
        print("OK | live provider | read-only explanation of 7.5% card discount, cash 84,083 KRW")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8100")
    parser.add_argument("--self-test", action="store_true", help="Run a temporary local server using the shipped artifacts.")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--live-llm", action="store_true", help="Send one real chat question through the configured provider.")
    arguments = parser.parse_args()
    if arguments.env_file:
        load_env_file(arguments.env_file)
    with endpoint(arguments) as url:
        check(url, arguments.live_llm)
