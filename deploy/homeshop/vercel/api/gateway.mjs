import { sessionRole } from "../lib/session.mjs";
import { createQuestionPolicy } from "../lib/question-scope.mjs";
import { planCatalog } from "../lib/plan-catalog.mjs";

const inputs = new Set(["search", "predict", "chat"]);
const checkQuestion = createQuestionPolicy(planCatalog);
const maxBody = 128 * 1024;

function failure(message, status) {
  return Response.json({ error: message }, { status, headers: { "Cache-Control": "no-store" } });
}

export default {
  async fetch(request) {
    const url = new URL(request.url);
    const route = url.searchParams.get("route");
    if (route !== "healthz" && !(await sessionRole(request))) return failure("사번 로그인이 필요합니다.", 401);
    const write = inputs.has(route);
    if (!write && route !== "healthz" && !/^plans(?:\/[0-9]{1,18})?$/.test(route)) {
      return failure("없는 API 경로입니다.", 404);
    }
    if (write ? request.method !== "POST" : !["GET", "HEAD"].includes(request.method)) {
      return failure("지원하지 않는 요청 방식입니다.", 405);
    }
    const origin = request.headers.get("origin");
    if (write && origin && origin !== url.origin) {
      return failure("대시보드와 같은 주소에서 요청해 주세요.", 403);
    }

    let body;
    if (write) {
      if (request.headers.get("content-type")?.split(";")[0].trim() !== "application/json") {
        return failure("JSON 형식으로 요청해 주세요.", 415);
      }
      if (Number(request.headers.get("content-length")) > maxBody) return failure("요청이 너무 큽니다.", 413);
      body = await request.arrayBuffer();
      if (body.byteLength > maxBody) return failure("요청이 너무 큽니다.", 413);
      if (route === "chat" || route === "search") {
        let input;
        try { input = JSON.parse(new TextDecoder("utf-8", {fatal:true}).decode(body)); }
        catch { return failure("올바른 JSON으로 요청해 주세요.", 400); }
        const checked = checkQuestion(route, input);
        if (checked.invalid) return failure("질문과 대화 기록 형식을 확인해 주세요.", 400);
        if (checked.local) return Response.json(checked.local, {headers:{"Cache-Control":"no-store"}});
        body = JSON.stringify(checked.payload);
      }
    }

    const { NCP_API_ORIGIN, NCP_API_USER, NCP_API_PASSWORD } = process.env;
    if (!NCP_API_ORIGIN?.startsWith("https://") || !NCP_API_USER || !NCP_API_PASSWORD) {
      return failure("대시보드 API 연결 설정을 확인해 주세요.", 503);
    }
    const path = route === "healthz" ? "/healthz" : "/api/demo/" + route;
    const credential = Buffer.from(NCP_API_USER + ":" + NCP_API_PASSWORD).toString("base64");
    try {
      const upstream = await fetch(new URL(path, NCP_API_ORIGIN), {
        method: request.method,
        headers: { "Authorization": "Basic " + credential, "Content-Type": "application/json" },
        body, redirect: "error", signal: AbortSignal.timeout(route === "chat" ? 120000 : 15000)
      });
      if (upstream.status === 401 || upstream.status === 403) {
        return failure("대시보드 API 연결 인증을 확인해 주세요.", 502);
      }
      return new Response(upstream.body, { status: upstream.status, headers: {
        "Content-Type": upstream.headers.get("content-type") || "application/json",
        "Cache-Control": "no-store"
      } });
    } catch {
      return failure("대시보드 API에 연결할 수 없습니다.", 502);
    }
  }
};
