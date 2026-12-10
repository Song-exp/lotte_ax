import { expiredCookie, sessionRole, startSession } from "../lib/session.mjs";

const privateHeaders = { "Cache-Control": "private, no-store" };

function redirect(location, cookie) {
  const headers = {...privateHeaders, Location: location};
  if (cookie) headers["Set-Cookie"] = cookie;
  return new Response(null, {status: 303, headers});
}

const destinations = new Map([["home", "/"], ["simulator", "/?mode=simulator"], ["architecture", "/model-architecture.html"]]);

function signInPage(viewAfter, error = "", status = 200) {
  const html = `<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>사번 로그인 · 프로모션 어시스턴트</title><style>
*{box-sizing:border-box}body{margin:0;color:#171717;background:#faf9f8;font:16px/1.6 "Malgun Gothic",sans-serif}
header{padding:18px clamp(18px,4vw,50px);border-bottom:1px solid #e8e6e4;background:white;display:flex;align-items:center;gap:16px}
header img{width:120px;height:auto}header span{font-weight:600;font-size:15px}main{max-width:400px;margin:clamp(58px,15vh,150px) auto;padding:0 22px}
h1{font-size:32px;margin:0 0 25px;letter-spacing:-.05em}label{display:block;font-weight:700;margin-bottom:8px}
input,button{width:100%;font:inherit;border-radius:6px;padding:12px 14px}input{border:1px solid #aaa;background:white}
input:focus{outline:2px solid #be2535;outline-offset:2px}button{border:0;margin-top:18px;background:#bf2032;color:white;font-weight:700;cursor:pointer}
.error{margin:8px 0 0;color:#ac1725;font-size:14px}</style></head>
<body><header><img src="/lotte-homeshopping-logo.png" alt="롯데홈쇼핑"><span>프로모션 어시스턴트</span></header>
<main><h1>사번 로그인</h1><form method="post" action="/api/session">
<input type="hidden" name="viewAfter" value="${viewAfter}">
<label for="employee-id">사번</label><input id="employee-id" name="employeeId" type="text" inputmode="numeric" maxlength="6" minlength="6" pattern="[0-9]{6}" placeholder="사번 6자리" autocomplete="username" required>
${error ? '<p class="error" role="alert">' + error + '</p>' : ""}
<button type="submit">로그인</button></form></main></body></html>`;
  return new Response(html, {status, headers: {...privateHeaders, "Content-Type": "text/html; charset=utf-8"}});
}

export default {
  async fetch(request) {
    const url = new URL(request.url);
    if (request.method === "GET" || request.method === "HEAD") {
      const role = await sessionRole(request);
      if (url.searchParams.get("view") === "login" || url.pathname === "/login") {
        const viewAfter = destinations.has(url.searchParams.get("viewAfter")) ? url.searchParams.get("viewAfter") : "home";
        return role ? redirect(destinations.get(viewAfter)) : signInPage(viewAfter);
      }
      return Response.json({role}, {status: role ? 200 : 401, headers: privateHeaders});
    }
    if (request.method !== "POST") return new Response(null, {status: 405, headers: privateHeaders});
    const origin = request.headers.get("origin");
    if (origin && origin !== url.origin) return new Response(null, {status: 403, headers: privateHeaders});
    if (request.headers.get("content-type")?.split(";")[0] !== "application/x-www-form-urlencoded") {
      return new Response(null, {status: 415, headers: privateHeaders});
    }
    const form = new URLSearchParams(await request.text());
    if (form.get("action") === "logout") return redirect("/login", expiredCookie);
    const id = form.get("employeeId") || "";
    const viewAfter = destinations.has(form.get("viewAfter")) ? form.get("viewAfter") : "home";
    if (id.length !== 6 || !/^[0-9]{6}$/.test(id)) return signInPage(viewAfter, "숫자 여섯 자리를 입력해 주세요.", 400);
    return redirect(destinations.get(viewAfter), await startSession(id === "000000" ? "admin" : "employee"));
  }
};
