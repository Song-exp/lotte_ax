"use strict";

(() => {
  const button = document.getElementById("competitor-info");
  const panel = document.getElementById("competitor-panel");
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

  function offerDetails(row) {
    const title = row.report_title || "";
    const marker = /증정|사은품|체험분|무료\s*체험|무이자|할인|적립|쿠폰|세일|SALE|방송에서만.+(?:더|추가)/i;
    const phrases = [];
    function collect(fragment) {
      for (const part of fragment.split("+")) {
        const text = part.trim().replace(/방송중/g, "방송 중").replace(/파츠(\d)/g, "파츠 $1")
          .replace(/(체험분|무료체험|추가)(\d)/g, "$1 $2").replace(/(병|박스)더/g, "$1 더");
        if (marker.test(text) && !phrases.includes(text)) phrases.push(text);
      }
    }
    const product = title.replace(/\[([^\]]+)\]|\(([^()]*)\)/g, (group, square, round) => {
      const fragment = square ?? round;
      if (!marker.test(fragment)) return group;
      collect(fragment);
      return "";
    }).split("+").filter((part, index) => {
      if (index === 0 || !marker.test(part)) return true;
      collect(part);
      return false;
    }).join("+").trim();
    const fallback = (row.benefit_terms || "").replace("방송 한정 추가 구성 문구", "방송 한정 추가 구성");
    return { product: phrases.length && product ? product : (row.schedule_title || title),
      benefit: phrases.join(" · ") || fallback || "혜택 정보 없음" };
  }

  function item(row, category) {
    const details = offerDetails(row);
    const start = (row.starts_at || "").slice(0, 16).replace("T", " ");
    const end = (row.ends_at || "").slice(0, 16).replace("T", " ");
    const endLabel = end.slice(0, 10) === start.slice(0, 10) ? end.slice(11) : end;
    const time = [start, endLabel].filter(Boolean).join("–");
    const heading = element("h4", null, "competitor-case-heading");
    const caption = [row.channel, time].filter(Boolean).join(" · ");
    if (/^https?:\/\//i.test(row.report_url || "")) {
      const source = element("a", caption);
      source.href = row.report_url;
      source.target = "_blank";
      source.rel = "noopener noreferrer";
      heading.append(source);
    } else {
      heading.textContent = caption;
    }
    const fields = element("dl", null, "competitor-fields");
    for (const [label, value] of [["품목", details.product], ["분류", row.family || category], ["적용 혜택", details.benefit]]) {
      fields.append(element("dt", label), element("dd", value));
    }
    const article = element("article");
    if (caption) article.append(heading);
    article.append(fields);
    return article;
  }

  function bind(result, plan) {
    dismiss();
    cases.replaceChildren();
    button.disabled = !plan;
    if (!plan) return;
    if (!result) {
      cases.append(element("p","경쟁사 사례를 불러오지 못했습니다."));
      return;
    }
    if (result.examples.length) {
      cases.append(...result.examples.map(row => item(row, result.category)));
    } else {
      cases.append(element("p","일치하는 경쟁사 사례가 없습니다."));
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
