const cookieName = "__Host-homeshop-session";
const lifetime = 8 * 60 * 60;
const encoder = new TextEncoder();

async function signingKey() {
  const secret = process.env.EMPLOYEE_SESSION_SECRET;
  if (!secret || secret.length < 32) throw new Error("Missing employee session signing key");
  return crypto.subtle.importKey("raw", encoder.encode(secret), {name: "HMAC", hash: "SHA-256"}, false, ["sign", "verify"]);
}

export async function startSession(role) {
  const expires = Math.floor(Date.now() / 1000) + lifetime;
  const payload = [role, expires, crypto.randomUUID()].join(".");
  const signature = await crypto.subtle.sign("HMAC", await signingKey(), encoder.encode(payload));
  const hex = Array.from(new Uint8Array(signature), byte => byte.toString(16).padStart(2, "0")).join("");
  return cookieName + "=" + payload + "." + hex + "; Path=/; Max-Age=" + lifetime + "; HttpOnly; Secure; SameSite=Lax";
}

export async function sessionRole(request) {
  const entry = (request.headers.get("cookie") || "").split(/;\s*/).find(part => part.startsWith(cookieName + "="));
  if (!entry) return null;
  const token = entry.slice(cookieName.length + 1);
  const match = /^(employee|admin)\.(\d{10})\.([a-f0-9-]{36})\.([0-9a-f]{64})$/.exec(token);
  if (!match || Number(match[2]) <= Date.now() / 1000) return null;
  const signature = Uint8Array.from(match[4].match(/../g), pair => parseInt(pair, 16));
  const valid = await crypto.subtle.verify("HMAC", await signingKey(), signature, encoder.encode(token.slice(0, -65)));
  return valid ? match[1] : null;
}

export const expiredCookie = cookieName + "=; Path=/; Max-Age=0; HttpOnly; Secure; SameSite=Lax";
