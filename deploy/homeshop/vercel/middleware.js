import { next } from "@vercel/functions";
import { sessionRole } from "./lib/session.mjs";

export default async function middleware(request) {
  const { pathname, searchParams } = new URL(request.url);
  if (["/login", "/api/session", "/healthz", "/lotte-homeshopping-logo.png"].includes(pathname)) return next();
  if (await sessionRole(request)) return next();
  const headers = { "Cache-Control": "private, no-store" };
  if (pathname.startsWith("/api/") || /\.(?!html$)[a-z0-9]+$/i.test(pathname)) {
    return Response.json({error: "사번 로그인이 필요합니다."}, {status: 401, headers});
  }
  let login = "/login";
  if (pathname === "/model-architecture.html") login += "?viewAfter=architecture";
  else if (searchParams.get("mode") === "simulator") login += "?viewAfter=simulator";
  return new Response(null, {status: 303, headers: {...headers, Location: login}});
}
