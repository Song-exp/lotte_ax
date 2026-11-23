"""One chat turn (docs/에이전트_설계.md 5.3). The LLM is called twice: to read the question and to word the answer.
Code fixes the condition, picks the planned tool calls, decides the verdict and checks the wording. Without an LLM,
or when its wording fails the check, the turn still answers from the fixed template."""

import hashlib
import json
import re
import time
from pathlib import Path

from agent import docs_index, tools
from agent.llm import LLMError
from agent.names import ARM_NAMES
from agent.payload import Payload, load
from agent.prompts import (COMPOSE_SCHEMA, COMPOSE_SYSTEM, INTERPRET_SCHEMA, INTERPRET_SYSTEM, PATCH_FIELDS,
                           SELECT_SCHEMA, SELECT_SYSTEM, VERSION)
from agent.refs import format_value, render
from agent.schema import ConditionError, new_condition, patched
from agent.verify import LIMIT_NAMES, check_answer, judge

REGISTRY = json.loads(Path(__file__).with_name("registry.json").read_text(encoding="utf-8"))
MAX_REWRITES = 2
# Without the benefit costs the comparison would treat card discounts and gifts as free, so they are asked for too.
HOMESHOP_REQUIRED = {"base_orders": "기준 순주문", "price": "판매가", "unit_cost": "상품 원가", "card_rate": "카드 할인율",
                     "card_take_up": "카드 적용률", "company_share": "할인 회사 부담률", "gift_cost": "사은품 원가·배송비"}
KEY_MEANING = {"units": "예상 판매", "revenue": "예상 매출", "gain": "무행사 대비 증분 이익", "lift_pct": "예상 증가율",
               "vs_current_gain": "현재안 대비 예상 이익 차이", "p10": "판매 P10", "p90": "판매 P90"}


class _Turn:
    def __init__(self, payload: Payload, condition: dict, llm):
        self.payload, self.condition, self.llm = payload, condition, llm
        self.results, self.calls, self.problems, self.llm_calls = {}, [], [], 0
        self.timings, self.tokens, self.compose = {}, {"input": 0, "output": 0}, "always"

    def call(self, name: str, function, **kwargs) -> dict:
        """A planned tool call, retried once if it breaks. Out-of-range and missing-input signals pass through."""
        started = time.perf_counter()
        for attempt in (1, 2):
            try:
                result = function(payload=self.payload, **kwargs)
                break
            except (tools.OutOfRange, tools.NeedInput):
                raise
            except Exception:
                if attempt == 2:
                    raise
        digest = hashlib.sha256(json.dumps(result, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:12]
        self.calls.append({"tool": function.__name__, "args": kwargs, "result_hash": digest})
        self.timings["tools"] = self.timings.get("tools", 0.0) + time.perf_counter() - started
        self.results[name] = result
        return result

    def ask(self, step: str, system: str, user: dict, schema: dict) -> dict:
        """One LLM call for `step` ("interpret" or "compose"), with its time and token use added to the turn log."""
        if self.llm is None:
            raise LLMError("LLM이 연결되지 않았습니다.")
        self.llm_calls += 1
        started = time.perf_counter()
        try:
            return self.llm.generate(system, json.dumps(user, ensure_ascii=False), schema, step=step)
        finally:
            self.timings[step] = self.timings.get(step, 0.0) + time.perf_counter() - started
            usage = getattr(self.llm, "last_usage", None) or {}
            for kind in self.tokens:
                self.tokens[kind] += usage.get(kind) or 0

    def reply(self, kind: str, **body) -> dict:
        return {"type": kind, "condition": self.condition, "data_version": self.payload.data_version, **body,
                "log": {"tool_calls": self.calls, "llm_calls": self.llm_calls, "problems": self.problems,
                        "timings": {step: round(seconds, 3) for step, seconds in self.timings.items()}, "tokens": self.tokens,
                        "prompt_version": VERSION, "model": getattr(self.llm, "name", None)}}


def run_turn(message: str, condition: dict | None = None, llm=None, payload: Payload | None = None,
             history=(), compose: str = "always") -> dict:
    """`history` holds the last turns as {question, intent, best, second, certainty}: labels only, no numbers.
    `compose` says when the LLM words the answer: "always", "why" (only for evidence and test-plan questions), "never"."""
    turn = _Turn(payload or load(), condition or new_condition(), llm)
    turn.compose = compose
    try:
        parsed = turn.ask("interpret", INTERPRET_SYSTEM, {"question": message, "condition": turn.condition,
                                                          "recent": list(history)[-2:]}, INTERPRET_SCHEMA)
    except LLMError as error:
        turn.problems.append(str(error))
        return turn.reply("error", text="질문을 해석하지 못했습니다. 대시보드 화면에서 조건을 직접 고를 수 있습니다.")
    try:
        turn.condition = patched(turn.condition, _patch(parsed))
    except ConditionError as error:
        return turn.reply("clarify", text=f"입력값을 확인해 주세요. {error}", missing=[error.field])
    intent = parsed["intent"]
    if intent == "unsupported":
        entry = next(row for row in REGISTRY["unsupported"] if row["topic"] == (parsed["topic"] or "other"))
        needs = f" 필요한 데이터: {entry['needs']}." if entry["needs"] else ""
        return turn.reply("answer", intent=intent, answer=_plain(entry["answer"] + needs))
    if intent == "explain":
        return _explain(turn, message, parsed)
    if intent == "proxy":
        cards = turn.call("proxy", tools.get_proxy_card, experiment=parsed["experiment"] or message)["cards"]
        text = " ".join(card["headline"] for card in cards) if cards else "해당하는 실험 카드를 찾지 못했습니다."
        return turn.reply("answer", intent=intent, answer=_plain(text, ["유형 평균 수준의 실험 결과이며 상품별 계산은 아닙니다."]))
    if turn.condition["mode"] == "homeshop":
        return _homeshop(turn, intent)
    return _store(turn, intent, parsed, message)


def _patch(parsed: dict) -> dict:
    patch = {}
    for name in ("mode", "current_plan", "alternatives"):
        if parsed.get(name) is not None:
            patch[name] = parsed[name]
    for name, (group, field) in PATCH_FIELDS.items():
        if name in parsed.get("clear", []):
            patch.setdefault(group, {})[field] = None
        elif parsed.get(name) is not None:
            patch.setdefault(group, {})[field] = parsed[name]
    if parsed.get("hs_gift_kind") is not None:
        patch.setdefault("homeshop_inputs", {})["gift_kind"] = parsed["hs_gift_kind"]
    return patch


def _plain(conclusion: str, caveats: list[str] | None = None) -> dict:
    return {"conclusion": conclusion, "reasons": [], "caveats": caveats or [], "table": [], "fallback": True}


def _store(turn: _Turn, intent: str, parsed: dict, message: str) -> dict:
    if parsed["item_query"]:
        found = turn.call("items", tools.find_item, query=parsed["item_query"])
        if not found["total"]:
            return turn.reply("answer", intent=intent, answer=_plain(found["reason"]))
        if found["total"] > 1:
            return turn.reply("clarify", text="어느 상품인가요?", missing=["item_id"], candidates=found["candidates"])
        item_id = found["candidates"][0]["id"]
        if turn.condition["item_id"] not in (None, item_id):
            # Stock, budget and unit cost belong to the product they were given for (the dashboard resets them too);
            # keep only what this message itself said.
            stale = {"constraints": {name: None for name in ("stock", "budget") if parsed.get(name) is None},
                     "profit_inputs": {} if parsed.get("unit_cost") is not None else {"unit_cost": None}}
            turn.condition = patched(turn.condition, stale, source="상품 변경으로 초기화")
        turn.condition = patched(turn.condition, {"item_id": item_id})
    condition = turn.condition
    if not condition["item_id"]:
        return turn.reply("clarify", text="어떤 상품을 볼까요? 상품 이름이나 코드를 알려 주세요.", missing=["item_id"])
    inputs = {"item_id": condition["item_id"], "alternatives": condition["alternatives"], **condition["profit_inputs"]}
    limits = {name: condition["constraints"][name] for name in ("stock", "budget", "min_margin_pct")}
    try:
        turn.call("baseline", tools.get_baseline, item_id=condition["item_id"])
        compare = turn.call("compare", tools.compare_benefits, current_plan=condition["current_plan"], **inputs)
    except tools.OutOfRange as error:
        return turn.reply("answer", intent=intent, answer=_plain(str(error)))
    verdict = turn.results["verdict"] = judge(compare, turn.call("limits", tools.check_limits, **inputs, **limits))
    if intent == "evidence":
        turn.call("evidence", tools.get_evidence, item_id=condition["item_id"])
    if verdict["plan_test_lifts"] and (verdict["needs_plan_test"] or intent == "test_plan"):
        turn.call("plan", tools.plan_test, **dict(zip(("lift_a_pct", "lift_b_pct"), verdict["plan_test_lifts"].values())))
    said = re.findall(r"\d[\d,]*(?:\.\d+)?", message)
    worded = turn.compose == "always" or (turn.compose == "why" and intent in ("evidence", "test_plan"))
    answer = (_compose(turn, message, said) if worded else None) or _template(turn.results)
    answer["table"], answer["item"] = _table(compare, verdict), compare["item"]["name"]
    answer["summary"] = _summary(compare, verdict)
    if intent == "evidence":
        answer["evidence"] = _evidence(turn.results["evidence"], verdict)
    extras = {}
    if turn.compose == "later" and turn.llm is not None:
        extras["wording"] = "pending"           # the table goes out now; the client asks for the LLM wording next
    if parsed.get("more_items"):
        extras["more"] = _more(turn, parsed["more_items"])
    return turn.reply("answer", intent=intent, answer=answer, verdict=verdict, **extras)


def _more(turn: _Turn, queries: list[str]) -> list[dict]:
    """Further products named in the same question, each compared on its own from the fixed template.
    They start without constraints or cost inputs: those belong to the product they were given for."""
    out = []
    for query in queries[:3]:
        sub = _Turn(turn.payload, patched(new_condition(), {"alternatives": turn.condition["alternatives"]}), None)
        sub.compose = "never"
        reply = _store(sub, "compare", {"item_query": query}, query)
        text = "에 맞는 상품이 여러 개입니다. 하나씩 물어봐 주세요."
        out.append({"item": reply["answer"]["item"] if "verdict" in reply else query,
                    "answer": reply["answer"] if reply["type"] == "answer" else _plain(f"\"{query}\"{text}")})
        turn.calls += sub.calls
    return out


def word_turn(message: str, condition: dict, intent: str, llm, payload: Payload | None = None) -> dict | None:
    """The LLM wording for a store answer first sent from the fixed template (compose="later"), or None when it
    cannot be worded. Everything is recomputed from the stored condition; nothing is taken from the client."""
    turn = _Turn(payload or load(), condition, llm)
    if condition["mode"] != "store" or not condition["item_id"]:
        return None
    reply = _store(turn, intent, {"item_query": None}, message)
    answer = reply.get("answer") or {}
    return None if answer.get("fallback", True) else {name: answer[name] for name in ("conclusion", "reasons", "caveats", "fallback")}


def _explain(turn: _Turn, message: str, parsed: dict) -> dict:
    """A method question: the LLM picks sections from the list of headings and the server quotes them as written."""
    index = docs_index.load()
    ids = None
    try:
        ids = turn.ask("select", SELECT_SYSTEM, {"question": message, "sections": index.catalog}, SELECT_SCHEMA)["ids"]
    except LLMError as error:
        turn.problems.append(str(error))
    found = index.answer(parsed.get("doc_query") or message, ids)
    turn.results["docs"] = {"sections": [quote["id"] for quote in found["quotes"]], "picked_by": found["picked_by"]}
    if not found["quotes"]:
        return turn.reply("answer", intent="explain", answer=_plain(
            "관련 문서 단락을 찾지 못했습니다. 대시보드의 근거 메뉴(모델 검증, 대조군·진단)를 참고해 주세요."))
    caveats = ["문서를 원문 그대로 옮겼습니다."]
    if any(quote["corrections"] for quote in found["quotes"]):
        caveats.append("일부 단락은 검토 뒤 고쳐 읽도록 된 곳입니다. 단락 아래의 고쳐 읽기를 따릅니다.")
    answer = _plain("관련 문서 단락입니다.", caveats)
    answer["quotes"] = found["quotes"]
    return turn.reply("answer", intent="explain", answer=answer)


def _keys(results: dict) -> dict:
    """Reference keys the LLM may use and what each one is. Values stay on the server."""
    keys = {}
    verdict = results["verdict"]
    for field, meaning in (("gap", "1·2순위 예상 이익 차이"), ("gap_low", "그 차이의 95% 구간 하한"),
                           ("gap_high", "그 차이의 95% 구간 상한"), ("p_best_pct", "재학습에서 1순위가 유지된 비율")):
        if verdict.get(field) is not None:
            keys[f"verdict.{field}"] = meaning
    for arm, row in results["compare"]["arms"].items():
        keys.update({f"compare.arms.{arm}.{field}": f"{row['name']} {meaning}"
                     for field, meaning in KEY_MEANING.items() if row.get(field) is not None})
    for arm, row in results["limits"]["arms"].items():
        keys.update({f"limits.arms.{arm}.{field}": f"{row['name']} {meaning}" for field, meaning in (
            ("p80", "P80 판매"), ("stock_need", "P80 재고 소요(증정분 포함)"), ("stock_short", "재고 부족량"), ("budget_over", "예산 초과액"),
            ("breakeven_pct", "손익분기 증가율")) if row.get(field) is not None})
    if results.get("plan", {}).get("required_rounds") is not None:
        keys["plan.required_rounds"] = "두 안을 구분하는 데 필요한 혜택당 회차 수(가정)"
    for arm in verdict["ranked"][:2] if "evidence" in results else ():
        row = results["evidence"]["types"].get(arm) or {}
        keys.update({f"evidence.types.{arm}.{field}": f"{row['name']} {meaning}" for field, meaning in (
            ("events", "유형의 학습 행사 수"), ("lift_units_pct", "유형 평균 수량 증가율"), ("wape_units", "유형의 검증 오차"))
            if row.get(field) is not None})
    keys["baseline.units"], keys["baseline.revenue"] = "무행사 기준수요(28일 판매)", "무행사 기준 매출"
    return keys


def _compose(turn: _Turn, message: str, said: list[str]) -> dict | None:
    verdict = turn.results["verdict"]
    brief = {"question": message, "keys": _keys(turn.results), "verdict": {
        name: verdict[name] for name in ("status", "best_name", "second_name", "certainty", "certainty_reason",
                                         "best_below_no_promo", "needs_plan_test", "notes")}
        | {"excluded": {ARM_NAMES[arm]: why for arm, why in verdict["excluded"].items()}}}
    for _ in range(1 + MAX_REWRITES):
        try:
            draft = turn.ask("compose", COMPOSE_SYSTEM, brief, COMPOSE_SCHEMA)
        except LLMError as error:
            turn.problems.append(str(error))
            return None
        checks = [check_answer(text, turn.results, said) for text in (draft["conclusion"], *draft["reasons"], *draft["caveats"])]
        problems = [problem for check in checks for problem in check["problems"]]
        if not problems:
            rendered = iter(check["rendered"] for check in checks)
            return {"conclusion": next(rendered), "reasons": [next(rendered) for _ in draft["reasons"]],
                    "caveats": list(rendered), "fallback": False}
        turn.problems += problems
        brief["rewrite_because"] = problems
    return None


def _template(results: dict) -> dict:
    """The fixed answer: everything in it was already decided by the verdict."""
    verdict = results["verdict"]
    if verdict["status"] == "ranked":
        lines = ["비교 가능 범위 안 1순위는 {{verdict.best_name}}, 2순위는 {{verdict.second_name}}이고 예상 이익 차이는 {{verdict.gap}}입니다."]
        if verdict["certainty"] == "차이 불확실":
            lines.append("이 차이의 95% 구간은 {{verdict.gap_low}} ~ {{verdict.gap_high}}로 0을 포함해 차이가 불확실합니다. 두 안을 함께 검토하세요.")
        elif verdict["certainty"] == "차이 확실":
            lines.append("이 차이의 95% 구간은 {{verdict.gap_low}} ~ {{verdict.gap_high}}로 0 밖입니다(모델 재학습 기준).")
        else:
            lines.append(verdict["certainty_reason"])
    elif verdict["status"] == "single":
        lines = [f"비교 가능 범위 안의 대안은 {{{{verdict.best_name}}}} 하나이고, 무행사 대비 예상 이익 차이는 "
                 f"{{{{compare.arms.{verdict['best']}.gain}}}}입니다. {verdict['certainty_reason']}"]
    else:
        lines = [verdict["certainty_reason"] + " 각 혜택 값은 참고로만 보세요."]
    if verdict["best_below_no_promo"]:
        lines.append("1순위 대안도 무행사보다 예상 이익이 낮습니다.")
    if results.get("plan", {}).get("required_rounds") is not None:
        lines.append("두 안을 구분하려면 혜택당 {{plan.required_rounds}}의 시험이 필요합니다(편의점 잡음 수준을 쓴 가정).")
    return {"conclusion": render(" ".join(lines), results)[0], "reasons": [], "fallback": True,
            "caveats": [*verdict["notes"], "금액은 예상 차이이며 이익 개선을 보장하지 않습니다."]}


def _summary(compare: dict, verdict: dict) -> dict:
    """The verdict card of the chat panel: the top two benefits, how sure the order is, and the gap's interval."""
    arms, best, second = compare["arms"], verdict["best"], verdict["second"]
    low, high = verdict.get("gap_low"), verdict.get("gap_high")
    return {"certainty": verdict["certainty"], "best": verdict["best_name"], "second": verdict["second_name"],
            "best_gain": format_value("gain", arms[best]["gain"]) if best else None,
            "second_gain": format_value("gain", arms[second]["gain"]) if second else None,
            "gap": format_value("gap", verdict["gap"]) if second else None,
            "low": None if low is None else format_value("gap_low", low),
            "high": None if high is None else format_value("gap_high", high),
            "range": None if low is None else [low, verdict["gap"], high]}


def _table(compare: dict, verdict: dict) -> list[dict]:
    rank = {arm: index + 1 for index, arm in enumerate(verdict["ranked"])}
    return [{"arm": arm, "name": row["name"], "current": arm == compare["current_plan"], "rank": rank.get(arm),
             "units": format_value("units", row["units"]),
             "range": "—" if row["p10"] is None else f"{format_value('units', row['p10'])} ~ {format_value('units', row['p90'])}",
             "gain": format_value("gain", row["gain"]), "vs_current": format_value("vs_current_gain", row["vs_current_gain"]),
             "badges": verdict["badges"].get(arm, [])} for arm, row in compare["arms"].items()]


def _evidence(evidence: dict, verdict: dict) -> dict:
    """What an evidence question is shown besides the comparison: this product's past events, and how the
    estimates behind the two top benefits were diagnosed."""
    history = [{"start": row["start"], "name": row["name"], "units": format_value("units", row["units"]),
                "effect": format_value("effect_units", row["effect_units"]),
                "pred_error": format_value("pred_error_pct", row["pred_error_pct"])} for row in evidence["history"]]
    outcomes = {"units": "수량", "revenue": "순매출"}
    diagnosis = []
    for arm in verdict["ranked"][:2]:
        row = evidence["types"].get(arm) or {}
        labels = [f"{outcomes[outcome]} {entry['diagnosis_label']}" for outcome, entry in (row.get("diagnosis") or {}).items()
                  if entry.get("diagnosis_label")]
        if labels:
            diagnosis.append(f"{row['name']} 유형 진단: " + ", ".join(labels))
    note = None if history else "이 상품의 분석 행사가 없어, 같은 중분류·대분류 행사로 학습한 모델 값입니다."
    return {"history": history, "diagnosis": diagnosis, "note": note}


def _homeshop(turn: _Turn, intent: str) -> dict:
    inputs = turn.condition["homeshop_inputs"]
    missing = [label for field, label in HOMESHOP_REQUIRED.items() if inputs[field] is None]
    if missing:
        return turn.reply("clarify", text="홈쇼핑 가정 계산에 필요한 값이 빠졌습니다: " + ", ".join(missing) + ".",
                          missing=[field for field in HOMESHOP_REQUIRED if inputs[field] is None])
    numbers = {name: value for name, value in inputs.items() if value is not None}
    limits = {name: turn.condition["constraints"][name] for name in ("stock", "budget", "min_margin_pct")}
    try:
        out = turn.call("homeshop", tools.simulate_homeshop, **numbers, **limits)
    except tools.NeedInput as error:
        return turn.reply("clarify", text=f"{error} 어느 쪽인가요?", missing=error.fields)
    best, second = out["ranking"]["best"], out["ranking"]["second"]
    if best is None:
        text = "재고·예산·최소 공헌이익률을 모두 충족하는 대안이 없습니다."
    else:
        text = f"제약을 충족한 대안 중 1순위는 {{{{homeshop.arms.{best}.name}}}}이고 증분 공헌이익은 {{{{homeshop.arms.{best}.delta}}}}입니다."
        if second:
            text += f" 차선안 {{{{homeshop.arms.{second}.name}}}}과의 차이는 {{{{homeshop.ranking.gap}}}}입니다."
    caveats = [*out["notes"], f"증가율 상태: {out['transfer_state']}"]
    caveats += [f"{row['name']} 증가율: {row['lift_source']}" for row in out["arms"].values() if row["lift_source"]]
    if out["unchecked"]:
        caveats.append("제약 미입력: " + ", ".join(LIMIT_NAMES[name] for name in out["unchecked"]))
    table = [{"arm": arm, "name": row["name"], "orders": format_value("orders", row["orders"]),
              "delta": format_value("delta", row["delta"]), "margin": format_value("margin_pct", row["margin_pct"]),
              "badges": ["제약 위반(" + "·".join(row["violations"]) + ")"] if row["violations"] else ["가정"]}
             for arm, row in out["arms"].items()]
    return turn.reply("answer", intent=intent, answer={
        "conclusion": render(text, turn.results)[0], "reasons": [], "caveats": caveats, "table": table, "fallback": True})
