"""Read-only dashboard explanations and planning-card search."""

import json
import os
import re
import urllib.parse
import urllib.request

from .explanation import TOPICS, explain_dashboard
from .service import RequestError
from .proposal import validate_proposal
from .search import CARD_CRITERIA, checked_history, literal_search, selected_cards


class ProviderError(RequestError):
    def __init__(self, message="LLM 호출을 완료하지 못했습니다. 제공자 연결과 도구 호출 지원을 확인해 주세요."):
        super().__init__(message, 502)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


GATEWAY_URL = "https://gateway-us.pydantic.dev/proxy/lotte-ax-challenge"
GATEWAY_MODEL = "gpt-6-sol"


class _JSONEndpoint:
    resource = ""

    def __init__(self, base_url, model, api_key, timeout=25):
        address = urllib.parse.urlsplit(base_url)
        if address.scheme != "https" and not (address.scheme == "http" and address.hostname in {"localhost", "127.0.0.1", "::1"}):
            raise ValueError("LLM_BASE_URL must use HTTPS (HTTP is permitted for loopback tests)")
        if not address.hostname or address.username or address.password or address.query or address.fragment:
            raise ValueError("Invalid LLM_BASE_URL")
        self.url, self.model, self.key = base_url.rstrip("/") + self.resource, model, api_key
        self.timeout = timeout
        self.opener = urllib.request.build_opener(NoRedirect())

    def _post(self, body):
        payload = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        request = urllib.request.Request(self.url, data=payload, method="POST", headers={
            "Content-Type": "application/json", "Authorization": "Bearer " + self.key,
        })
        try:
            with self.opener.open(request, timeout=self.timeout) as reply:
                data = reply.read(1_000_001)
                if len(data) > 1_000_000:
                    raise ProviderError()
                parsed = json.loads(data)
                if not isinstance(parsed, dict):
                    raise ProviderError()
                return parsed
        except (OSError, ValueError) as exc:
            raise ProviderError() from exc


class ChatCompletions(_JSONEndpoint):
    resource = "/chat/completions"

    def complete(self, messages, tools):
        choice = {"type": "function", "function": {"name": tools[0]["function"]["name"]}} if len(tools) == 1 else "auto"
        data = self._post(dict(model=self.model, messages=messages, tools=tools, tool_choice=choice))
        try:
            message = data["choices"][0]["message"]
            if not isinstance(message, dict) or message.get("role") != "assistant":
                raise ProviderError()
            return message
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError() from exc


class Responses(_JSONEndpoint):
    resource = "/responses"

    def complete(self, messages, tools):
        items = []
        for message in messages[1:]:
            if "response_items" in message:
                # Replay reasoning, messages and function_call items exactly as supplied by the gateway.
                items.extend(message["response_items"])
            elif message["role"] == "tool":
                items.append(dict(type="function_call_output", call_id=message["tool_call_id"], output=message["content"]))
            else:
                items.append(dict(role=message["role"], content=message["content"]))
        functions = [dict(type="function", **tool["function"], strict=True) for tool in tools]
        choice = {"type": "function", "name": functions[0]["name"]} if len(functions) == 1 else "auto"
        data = self._post(dict(model=self.model, instructions=messages[0]["content"], input=items, tools=functions,
                               store=False, include=["reasoning.encrypted_content"], tool_choice=choice))
        output = data.get("output")
        if data.get("error") or data.get("status", "completed") != "completed" or not isinstance(output, list):
            raise ProviderError()
        calls = []
        for item in output:
            if not isinstance(item, dict):
                raise ProviderError()
            if item.get("type") == "function_call":
                call_id = item.get("call_id")
                if not isinstance(call_id, str) or not call_id or not isinstance(item.get("name"), str) or not isinstance(item.get("arguments"), str):
                    raise ProviderError()
                calls.append(dict(type="function", id=call_id, function={"name": item["name"], "arguments": item["arguments"]}))
        return {"role": "assistant", "tool_calls": calls, "response_items": output}


def provider_from_env():
    def setting(*names):
        return next((os.environ[n].strip() for n in names if os.environ.get(n, "").strip()), "")
    provider = setting("LLM_PROVIDER") or "responses"
    if provider in {"responses", "openai_responses"}:
        key = setting("GATEWAY_KEY", "OPENAI_API_KEY", "LLM_API_KEY")
        if not key:
            return None
        return Responses(setting("OPENAI_BASE_URL", "LLM_BASE_URL") or GATEWAY_URL,
                         setting("LLM_MODEL", "OPENAI_MODEL") or GATEWAY_MODEL, key)
    if provider in {"chat_completions", "openai_compatible", "openai"}:
        key = setting("LLM_API_KEY", "OPENAI_API_KEY")
        if not key:
            return None
        model = setting("LLM_MODEL", "OPENAI_MODEL")
        if not model:
            raise ValueError("Set LLM_MODEL for the selected Chat Completions endpoint")
        return ChatCompletions(setting("LLM_BASE_URL", "OPENAI_BASE_URL") or "https://api.openai.com/v1", model, key)
    raise ValueError("Set LLM_PROVIDER to responses or chat_completions")


def function(name, description, props):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}}}


GUIDE = "화면 수치를 물어보거나 다른 기획안을 검색해 보세요. 조작 방법은 ‘대시보드 설명서’에서 확인할 수 있습니다."
DASHBOARD_MANUAL = (
    "기획안 열기 · 홈에서 상품명이나 채널을 검색하고 방송 카드를 누르세요.\n\n"
    "조건 조정 · ‘매출 목표’에 금액을 입력하세요. ‘프로모션 구성’에서 혜택 하나를 선택하고 슬라이더로 값을 조절하세요. 체크를 풀면 미적용, ‘AI추천으로 복원’을 누르면 모델 추천안으로 돌아갑니다.\n\n"
    "결과 확인 · ‘화면 수치 해석’을 누르면 현재 결과를 설명합니다. ‘경쟁사 사례 보기’에 마우스를 올리거나 누르면 유사 방송 사례가 열립니다.\n\n"
    "방송 전환 · ‘다른 기획안 보기’에서 카드를 선택하세요. 왼쪽 위 롯데홈쇼핑 로고를 누르면 새 대화가 시작됩니다."
)

ROUTER = """홈쇼핑 대시보드의 읽기 전용 채팅이다. route_chat에 요청 한 건의 분류만 반환한다.
explain_dashboard는 현재 화면 수치의 의미나 판단 근거에 답할 때 사용한다. 관련 topics만 고른다.
profit은 예상 공헌이익·증분·진행 판단, sales는 예상 매출액(총주문), comparison은 그래프의 추정과 실측 차이·실제 대조 방송,
benefits는 결제 부담·할인·적립·사은품, goal은 매출목표·사후 달성률, overview는 전체 요약이다.
search_plans는 다른 기획안을 찾거나 나열하는 요청이다. 상품명만 입력해도 검색이다. catalog에 있는 방송 중
조건에 맞는 ID만 순서대로 ids에 담는다. 검색하지 않을 때 ids=[], 해석하지 않을 때 topics=[]이다.
화면 사용법·조정 방법은 dashboard_manual이다. 혜택 변경·추천안 적용을 대신 실행해 달라는 요청, 화면에 없는 지표나 무관한 질문은 guide로 분류한다.
검색 결과와 직전 질문에 대한 후속 질문은 history를 사용한다. 화면의 값은 서버가 확정한다."""
# Use the same field meanings and search criteria as the stand-alone catalog search.
ROUTER += "\n" + CARD_CRITERIA


def route_question(provider, text, screen, history, cards):
    schema = {"action": {"type": "string", "enum": ["explain_dashboard", "search_plans", "dashboard_manual", "guide"]},
              "topics": {"type": "array", "items": {"type": "string", "enum": list(TOPICS)}},
              "ids": {"type": "array", "items": {"type": "integer", "enum": [p["broadcast_id"] for p in cards]}}}
    messages = [{"role": "system", "content": ROUTER}, {"role": "user", "content": json.dumps(
        {"question": text, "current_screen": screen, "history": history, "catalog": cards}, ensure_ascii=False)}]
    reply = provider.complete(messages, [function("route_chat", "질문의 주제 또는 조회할 후보를 고른다.", schema)])
    try:
        (call,) = reply["tool_calls"]
        if call["function"]["name"] != "route_chat":
            raise ValueError
        args = json.loads(call["function"]["arguments"])
        action, ids, topics = args["action"], args["ids"], args["topics"]
        if (set(args) != set(schema) or action not in schema["action"]["enum"]
                or not isinstance(topics, list) or any(t not in TOPICS for t in topics)
                or (action != "explain_dashboard" and topics) or (action != "search_plans" and ids)):
            raise ValueError
        matches = selected_cards(cards, ids)
        return action, list(dict.fromkeys(topics)) or ["overview"], matches
    except (KeyError, TypeError, ValueError) as exc:
        raise ProviderError("질문을 해석하지 못했습니다. 화면 수치나 찾으려는 기획안을 알려 주세요.") from exc


def offline_route(text, cards):
    query = text.replace("다른", " ").strip()
    if re.search(r"설명서|사용법|조작법|조절.*방법|어떻게.*(?:조절|조정|바꾸)", query):
        return "dashboard_manual", [], []
    if re.search(r"바꿔|변경해|적용해|복원해|계산해\s*줘.*변경", query):
        return "guide", [], []
    metrics = {"goal": r"목표|달성률|순매출", "comparison": r"그래프|막대|실측|유사\s*사례|대조",
               "profit": r"공헌|이익|증분|권장|보류", "benefits": r"부담|결제|액면|혜택액|청구"}
    topics = [key for key, pattern in metrics.items() if re.search(pattern, text)]
    if re.search(r"예상\s*매출|총주문|매출액", text) and not re.search(r"순매출|매출\s*목표", text):
        topics.append("sales")
    if re.search(r"찾아|검색|목록|다른\s*(?:방송|기획)|기획안.*보여", text) or not topics:
        matches, complete = literal_search(cards, query)
        if complete or re.search(r"찾아|검색|목록", text):
            return "search_plans", [], matches if complete else []
    if topics or re.search(r"화면|설명|해석|요약", text):
        return "explain_dashboard", topics or ["overview"], []
    return "guide", [], []


def chat(service, provider, body):
    if set(body) - {"message", "broadcast_id", "setting", "proposal", "goal_krw", "history"}:
        raise RequestError("지원하지 않는 채팅 입력입니다.")
    text = body.get("message")
    if not isinstance(text, str) or not text.strip() or len(text) > 2000:
        raise RequestError("질문은 1~2,000자로 입력해 주세요.")
    text = text.strip()
    history = checked_history(service, body.get("history", []))
    bid = service.select_id(body["broadcast_id"]) if "broadcast_id" in body else None
    setting = body.get("setting")
    if setting == "custom":
        try:
            proposal = validate_proposal(body.get("proposal"))
        except ValueError as exc:
            raise RequestError(str(exc)) from exc
    elif "proposal" in body:
        raise RequestError("화면의 custom 설정에만 혜택 입력이 필요합니다.")
    elif setting is not None:
        service.select_setting(setting)
    goal = body.get("goal_krw")
    if goal is not None and (type(goal) is not int or not 0 < goal <= 2**53 - 1):
        raise RequestError("입력 목표는 양의 정수 금액이어야 합니다.")
    if bid is None and (setting is not None or "goal_krw" in body):
        raise RequestError("현재 화면의 방송 ID가 필요합니다.")

    catalog = service.list_plans()["plans"]
    plan = next((p for p in catalog if p["broadcast_id"] == bid), {})
    screen = {k: plan[k] for k in ("broadcast_id", "product", "channel", "category_name") if k in plan}
    if setting is not None:
        screen["setting"] = setting
        if setting == "custom":
            screen["proposal"] = proposal
        screen["goal_krw"] = body.get("goal_krw", plan["target_net_sales_krw"])
    cards = [p for p in catalog if p["broadcast_id"] != bid]
    if text == "대시보드 설명서":
        action, topics, matches = "dashboard_manual", [], []
    elif text == "화면 수치 해석":
        action, topics, matches = "explain_dashboard", ["overview"], []
    elif text in {"프로모션 결정 대기 중인 기획안 모두 보기", "방송 10개 모두 보기", "다른 기획안 보기"}:
        action, topics, matches = "search_plans", [], cards
    elif provider:
        action, topics, matches = route_question(provider, text, screen, history, cards)
    else:
        action, topics, matches = offline_route(text, cards)

    if action == "search_plans":
        count = len(matches)
        answer = f"조건에 맞는 기획안 {count}건입니다. 카드를 누르면 해당 방송을 볼 수 있습니다." if count else "조건에 맞는 방송이 없습니다. 상품명이나 채널을 바꿔 검색해 보세요."
        return {"answer": answer, "plans": matches, "count": count, "tool_calls": [action]}
    if bid is None and action in {"dashboard_manual", "guide"}:
        return {"answer": "상품이나 키워드로 검색한 뒤 기획안을 선택해 주세요.", "tool_calls": []}
    if action == "dashboard_manual":
        return {"answer": DASHBOARD_MANUAL, "tool_calls": [action]}
    if action == "guide":
        return {"answer": GUIDE, "tool_calls": []}
    if bid is None:
        answer = "홈에서는 기획안을 먼저 선택해 주세요. 방송 카드를 열면 화면에 보이는 수치를 설명해 드립니다."
    elif setting is None:
        answer = "현재 화면에는 확정된 계산 결과가 없습니다. 화면에 결과가 표시되면 다시 물어봐 주세요."
    else:
        result = service.predict_proposal(bid, proposal) if setting == "custom" else service.predict(bid, setting)
        answer = explain_dashboard(result, topics, body.get("goal_krw", result["plan"]["target_net_sales_krw"]))
    return {"answer": answer, "tool_calls": [action]}
