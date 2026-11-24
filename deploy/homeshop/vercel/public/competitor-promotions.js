"use strict";

(() => {
  const button = document.getElementById("competitor-info");
  const panel = document.getElementById("competitor-panel");
  const context = document.getElementById("competitor-context");
  const cases = document.getElementById("competitor-cases");
  let timer, pinned = false, restoringFocus = false;

  function dismiss(returnFocus = false) {
    clearTimeout(timer);
    pinned = false;
    if (panel.hidden) return;
    if (panel.hidePopover) panel.hidePopover();
    panel.hidden = true;
    button.setAttribute("aria-expanded", "false");
    if (returnFocus) {
      restoringFocus = true;
      button.focus({preventScroll:true});
      restoringFocus = false;
    }
  }

  function position() {
    if (panel.hidden) return;
    const anchor = button.getBoundingClientRect();
    if (anchor.bottom <= 0 || anchor.top >= innerHeight) return dismiss();
    const below = innerHeight - anchor.bottom - 14;
    const above = anchor.top - 14;
    const useBelow = below >= Math.min(360, panel.scrollHeight) || below >= above;
    panel.style.maxHeight = Math.max(80, useBelow ? below : above) + "px";
    const left = Math.min(Math.max(8, anchor.left - 16), innerWidth - panel.offsetWidth - 8);
    panel.style.left = left + "px";
    panel.style.top = (useBelow ? anchor.bottom + 4 : anchor.top - 4 - panel.offsetHeight) + "px";
  }

  function open() {
    clearTimeout(timer);
    if (button.disabled || restoringFocus || !panel.hidden) return;
    panel.hidden = false;
    if (panel.showPopover) panel.showPopover();
    button.setAttribute("aria-expanded", "true");
    panel.scrollTop = 0;
    position();
  }

  function leave() {
    clearTimeout(timer);
    timer = setTimeout(() => {
      if (!pinned && !panel.matches(":hover") && !button.matches(":hover")
          && !panel.contains(document.activeElement) && !button.matches(":focus-visible")) dismiss();
    }, 220);
  }

  function addLink(parent, url, text) {
    if (!url?.startsWith("https://")) return;
    const a = element("a", text);
    a.href = url;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    parent.append(a);
  }

  function item(row) {
    const article = element("article");
    const start = row.starts_at.slice(0,16).replace("T"," ");
    const end = row.ends_at.slice(0,10) === row.starts_at.slice(0,10) ? row.ends_at.slice(11,16) : row.ends_at.slice(0,16).replace("T"," ");
    const time = row.clock_difference_minutes == null ? "" : " · 시작 시각 "+row.clock_difference_minutes+"분 차이";
    const label = row.match === "category_and_time" ? "중분류만 일치" :
      row.match === "product_only" ? "품목만 유사" : row.match_label;
    article.append(element("strong",row.channel+" · "+start+"~"+end),
      element("p",label+(row.family ? " · "+row.family : "")+time,"competitor-match"),
      element("p",row.report_title,"competitor-offer"));
    const links = element("div",null,"competitor-links");
    addLink(links,row.report_url,"혜택 원문");
    addLink(links,row.schedule_archive,"편성표 원본");
    article.append(links);
    return article;
  }

  function bind(result, plan) {
    dismiss();
    cases.replaceChildren();
    context.textContent = "";
    button.disabled = !plan;
    if (!plan) return;
    if (!result) {
      context.textContent = "방송 " + plan.broadcast_id + " · " + plan.product;
      cases.append(element("p","현재 서버가 이 방송의 경쟁사 사례를 반환하지 않았습니다."));
      return;
    }
    context.textContent = result.category+" 중분류 · "+result.before.slice(0,16).replace("T"," ")+" 이전 방송 · 한국시간 기준 ±"+result.window_minutes+"분";
    if (result.examples.length) {
      cases.append(...result.examples.map(item));
    } else {
      cases.append(element("p","수집한 296건 중 이 방송에 연결할 유사 품목이나 같은 중분류·시간대의 편성이 없습니다."));
    }
  }

  button.addEventListener("pointerenter", e => { if (e.pointerType !== "touch") open(); });
  button.addEventListener("pointerleave", leave);
  panel.addEventListener("pointerenter", () => clearTimeout(timer));
  panel.addEventListener("pointerleave", leave);
  button.addEventListener("focus", () => { if (button.matches(":focus-visible")) open(); });
  button.addEventListener("click", () => { if (pinned) dismiss(); else { open(); pinned = true; } });
  document.getElementById("competitor-close").addEventListener("click", () => dismiss(true));
  document.addEventListener("pointerdown", e => {
    if (!panel.hidden && !panel.contains(e.target) && !button.contains(e.target)) dismiss();
  });
  document.addEventListener("focusin", e => {
    if (!panel.hidden && !panel.contains(e.target) && e.target !== button) dismiss();
  });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && !panel.hidden) {
      e.preventDefault();
      dismiss(panel.contains(document.activeElement));
    }
  });
  window.addEventListener("resize",position);
  window.addEventListener("scroll",e => { if (e.target !== panel) position(); },true);
  window.competitorPromotions = {bind};
})();
