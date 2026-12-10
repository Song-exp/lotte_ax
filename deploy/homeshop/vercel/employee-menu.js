(() => {
  const account = document.querySelector(".employee-account");
  fetch("/api/session", {cache: "no-store"}).then(response => {
    if (response.status === 401) return location.replace("/login");
    if (response.ok) return response.json();
  }).then(session => {
    if (!session) return;
    account.querySelector("span").textContent = session.role === "admin" ? "관리자" : "사원";
    account.hidden = false;
  }).catch(() => {});
  addEventListener("pageshow", event => { if (event.persisted) location.reload(); });
})();
