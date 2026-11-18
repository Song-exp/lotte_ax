# ①②③ 논문 페이지 재서술 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** ①②③ 10편 논문 조각을 기본지식 수준의 설명체로 다시 쓰고, 원문 세부는 접는 상자로 옮긴다.

**Architecture:** 조각(`reference/study/content/*.html`)만 다시 쓰고 `build.py`로 재생성한다. 템플릿에는 `details.src-detail` 스타일과 편집 모드에서 summary 잠금만 추가한다.

**Tech Stack:** 정적 HTML 조각, vanilla JS 템플릿, Python build + unittest.

**Spec:** `docs/superpowers/specs/2026-11-18-paper-pages-rewrite-design.md`

## Global Constraints
- 대상: C7 C2 C6 C1 D1 C3 R1 P4 P1 P2. K0–K7, F1 변경 금지.
- 섹션 순서 `meta, summary, problem, data, method, [example], findings, limits, links` 유지.
- 접는 상자 마크업은 정확히 `<details class="src-detail"><summary>원문 세부</summary> … </details>`.
- 새 사실 금지. 숫자 예시는 "가상" 표시. 쪽수는 문장 끝 괄호.
- BANNED 단어(links 밖): 우리 프로젝트, 편의점, 본선, 연습 데이터, 방법론_확정.
- 커밋은 사용자가 요청할 때만.

## Review Focus
- 편집 모드에서 summary에 스페이스/엔터 → 상자가 토글되거나 summary 텍스트가 깨지면 안 됨 (summary contenteditable=false).
- 접힌 상자 안 수식 → 펼쳤을 때 KaTeX 렌더가 되어 있어야 함.
- 상자 안 단어 드래그 메모 → 저장·새로고침 후 유지.
- "원래대로" → 상자 포함 원본으로 복원.
- 모바일 375px에서 상자 안 표가 가로 넘침 없이 스크롤.

---

### Task 1: 접는 상자 지원 (템플릿 + 테스트)

**Files:**
- Modify: `reference/study/template.html` (CSS, `enterEdit`/`leaveEdit`)
- Test: `reference/study/test_study.py`

- [ ] TestContent에 `test_details_markup` 추가: 논문 조각마다 `text.count("<details") == text.count('<details class="src-detail"><summary>원문 세부</summary>')`.
- [ ] TestBuild에 `.src-detail` CSS 존재, `lockSummary` 존재 단언 추가.
- [ ] 실행해 실패 확인: `python -I reference/study/test_study.py`
- [ ] CSS `details.src-detail`(border, note 배경, summary 커서·muted 색) 추가. `lockSummary(root)`: `summary` 요소에 contenteditable=false; `enterEdit`에서 호출, `leaveEdit`에서 속성 제거. (`cleanClone`은 이미 모든 contenteditable 제거.)
- [ ] 테스트 통과 확인.

### Task 2: C7 시범 재서술 → 사용자 확인 (체크포인트)

**Files:** Modify `reference/study/content/C7.html`

- [ ] 서술 규칙(스펙 1–7)대로 다시 쓰기. 데이터 세부·IC 수식·추론 세부·원문 표 수치는 섹션 끝 접는 상자로.
- [ ] 빌드·테스트 통과, 브라우저에서 수식 오류 0 확인.
- [ ] 사용자에게 보여 주고 피드백 반영. 승인 전 Task 3 금지.

### Task 3: 나머지 9편

**Files:** Modify `reference/study/content/{C2,C6,C1,D1,C3,R1,P4,P1,P2}.html`

- [ ] C7에서 승인된 형식으로 각 편 재서술 (원문 사실은 현재 조각 + `reference/papers/notes/`의 카드·해설에서만).
- [ ] 편마다 빌드·테스트 통과.

### Task 4: 전체 확인
- [ ] `python -I reference/study/test_study.py` 통과.
- [ ] 로컬 서버로 열어 10편 수식 오류 0, Review Focus 5개 수동 확인, 테스트 데이터 정리.
