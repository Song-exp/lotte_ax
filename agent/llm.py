"""LLM adapter (docs/에이전트_설계.md 5.3): any provider works with a key. Configure with LLM_PROVIDER, LLM_API_KEY,
LLM_MODEL and, for OpenAI-compatible endpoints, LLM_BASE_URL. `generate` returns a dict that fits the JSON schema."""

import json
import os
import urllib.error
import urllib.request

TIMEOUT = 30.0
CLAUDE_MODEL = "claude-opus-5-5"


class LLMError(RuntimeError):
    """The call failed or the answer did not fit the schema; the orchestrator falls back to the fixed answer."""


def conform(value, schema: dict, path: str = "answer"):
    """Checks the part of JSON Schema the prompts use (type, enum, properties, required, items, anyOf)."""
    if "anyOf" in schema:
        errors = []
        for option in schema["anyOf"]:
            try:
                return conform(value, option, path)
            except LLMError as error:
                errors.append(str(error))
        raise LLMError(errors[0])
    kind = schema.get("type")
    ok = {"object": isinstance(value, dict), "array": isinstance(value, list), "string": isinstance(value, str),
          "number": isinstance(value, (int, float)) and not isinstance(value, bool), "null": value is None,
          "boolean": isinstance(value, bool)}.get(kind, True)
    if not ok:
        raise LLMError(f"{path}: {kind} 형식이 아닙니다")
    if "enum" in schema and value not in schema["enum"]:
        raise LLMError(f"{path}: 허용되지 않는 값 {value!r}")
    if kind == "object":
        for name in schema.get("required", []):
            if name not in value:
                raise LLMError(f"{path}.{name}: 빠졌습니다")
        for name, child in schema.get("properties", {}).items():
            if name in value:
                conform(value[name], child, f"{path}.{name}")
        if schema.get("additionalProperties") is False:
            extra = set(value) - set(schema.get("properties", {}))
            if extra:
                raise LLMError(f"{path}: 알 수 없는 항목 {sorted(extra)}")
    if kind == "array":
        for index, entry in enumerate(value):
            conform(entry, schema.get("items", {}), f"{path}[{index}]")
    return value


def parse_json(text: str, schema: dict) -> dict:
    body = text.strip()
    if body.startswith("```"):
        body = body.strip("`").removeprefix("json").strip()
    try:
        return conform(json.loads(body), schema)
    except json.JSONDecodeError as error:
        raise LLMError(f"JSON이 아닙니다: {error}") from error


class OpenAICompatible:
    """Any endpoint that speaks the OpenAI chat-completions format (CLOVA Studio, Gemini, OpenAI, ...)."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = TIMEOUT):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key, self.model, self.timeout = api_key, model, timeout
        self.name = f"openai_compatible:{model}"

    def _post(self, body: dict) -> str:
        request = urllib.request.Request(self.url, data=json.dumps(body).encode("utf-8"), method="POST", headers={
            "Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))["choices"][0]["message"]["content"]

    def generate(self, system: str, user: str, schema: dict) -> dict:
        body = {"model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        structured = {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema, "strict": True}}
        try:
            try:
                text = self._post({**body, "response_format": structured})
            except urllib.error.HTTPError as error:
                if error.code != 400:
                    raise
                # The model does not take a JSON schema: ask for JSON in the prompt and check it here instead.
                hint = "\n\n다음 JSON Schema에 맞는 JSON 하나만 출력하세요.\n" + json.dumps(schema, ensure_ascii=False)
                text = self._post({**body, "messages": [body["messages"][0], {"role": "user", "content": user + hint}]})
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as error:
            raise LLMError(f"LLM 호출 실패: {error}") from error
        return parse_json(text or "", schema)


class Claude:
    """Claude through the official SDK, with structured outputs. Thinking stays adaptive; effort bounds the latency."""

    def __init__(self, api_key: str, model: str = CLAUDE_MODEL, timeout: float = TIMEOUT, effort: str = "low"):
        try:
            import anthropic
        except ImportError as error:
            raise LLMError("anthropic 패키지가 없습니다: pip install -r agent/requirements.txt") from error
        self._anthropic = anthropic
        self.client = anthropic.Anthropic(api_key=api_key, timeout=timeout)
        self.model, self.effort = model, effort
        self.name = f"anthropic:{model}"

    def _create(self, system: str, user: str, output_config: dict):
        # Server-side fallback: if the model declines a request, the API re-runs it on a fallback model in the same call.
        return self.client.beta.messages.create(
            model=self.model, max_tokens=16000, system=system, messages=[{"role": "user", "content": user}],
            output_config=output_config, betas=["server-side-fallback-2026-07-01"], fallbacks="default")

    def generate(self, system: str, user: str, schema: dict) -> dict:
        try:
            try:
                response = self._create(system, user, {"effort": self.effort, "format": {"type": "json_schema", "schema": schema}})
            except self._anthropic.BadRequestError:
                # The request was refused as written (for example a schema feature the API does not take):
                # ask for JSON in the prompt and check it here instead.
                hint = "\n\n다음 JSON Schema에 맞는 JSON 하나만 출력하세요.\n" + json.dumps(schema, ensure_ascii=False)
                response = self._create(system, user + hint, {"effort": self.effort})
        except self._anthropic.APIError as error:
            raise LLMError(f"LLM 호출 실패: {error}") from error
        if response.stop_reason != "end_turn":
            raise LLMError(f"LLM이 답을 끝내지 못했습니다: {response.stop_reason}")
        return parse_json(next(block.text for block in response.content if block.type == "text"), schema)


def from_env(env=None):
    env = os.environ if env is None else env
    provider, key = env.get("LLM_PROVIDER", "").strip(), env.get("LLM_API_KEY", "").strip()
    if not provider or not key:
        raise LLMError("LLM_PROVIDER와 LLM_API_KEY를 .env에 넣어 주세요 (.env.example 참고).")
    if provider == "anthropic":
        return Claude(key, env.get("LLM_MODEL", "").strip() or CLAUDE_MODEL)
    if provider == "openai_compatible":
        base, model = env.get("LLM_BASE_URL", "").strip(), env.get("LLM_MODEL", "").strip()
        if not base or not model:
            raise LLMError("openai_compatible은 LLM_BASE_URL과 LLM_MODEL이 필요합니다.")
        return OpenAICompatible(base, key, model)
    raise LLMError(f"알 수 없는 LLM_PROVIDER: {provider} (anthropic 또는 openai_compatible)")
