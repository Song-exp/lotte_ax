# 선행연구 스터디 HTML Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 필독 11편을 논문당 한 페이지로 보여 주고, 글 수정·이미지 추가가 되는 단일 HTML `reference/선행연구_스터디.html`을 만든다.

**Architecture:** 논문 내용은 `reference/study/content/<ID>.html` 조각 11개로 따로 쓴다(카드+해설 재구성). `reference/study/build.py`가 `template.html`(레이아웃·CSS·편집 JS)에 조각을 끼워 단일 HTML을 만든다. 편집 결과는 IndexedDB에 자동 저장되고, "파일에 저장"은 현재 상태를 굳힌 HTML 전체를 파일로 쓴다.

**Tech Stack:** HTML/CSS/vanilla JS, KaTeX 0.16.9 (cdnjs), Python 3.11 표준 라이브러리(build·test), unittest.

**Spec:** `docs/superpowers/specs/2026-11-18-paper-study-html-design.md`

## Global Constraints
- 대상 ID와 분류: ① C1·C2·C6·C7 / ② D1·C3·R1 / ③ P4·P1·P2 / ④ F1. A2·R2 제외.
- 본문은 논문 자체 내용만. 프로젝트 적용(▶ 적용, 🚫 적용 가능성, "우리 프로젝트에서", 프로젝트 특유 비판)과 다른 논문 설명은 "관련 링크" 절의 링크로만.
- 새 사실 추가 금지. 카드·해설 문장을 최대한 그대로 쓴다.
- 섹션 순서(조각 내 `<section data-sec>` 값): `meta, summary, problem, data, method, example, findings, limits, links`. `example`은 해설에 가상 예시가 없으면 생략 가능.
- 링크는 HTML 파일 기준 상대경로 (`papers/sota/...pdf`, `papers/notes/...md`, `방법론_확정.md`).
- 외부 스크립트는 cdnjs만, 버전 고정.

## Review Focus
- 큰 이미지 붙여넣기(수 MB) — 자동 저장이 실패해도 편집 중인 내용이 사라지지 않고 경고가 떠야 한다. (Task 3 브라우저 확인 4)
- File System Access API 미지원 브라우저 — 다운로드로 대체되어야 한다. (Task 3 확인 5)
- 저장한 HTML을 다시 열었을 때 IndexedDB의 옛 편집본이 파일 내용을 덮으면 안 된다 — 파일에 굳힌 버전 번호가 더 새로우면 파일 우선. (Task 3 확인 6)
- 수식 편집 — KaTeX 렌더 결과를 고치면 수식이 깨진다. 편집 모드에서는 렌더 전 원문(`data-tex`)을 보여 준다. (Task 3 확인 3)
- 조각에 프로젝트 내용이 섞여 들어감 — 금지어 검사로 잡는다. (Task 1 테스트)

---

### Task 1: 논문 조각 11개

**Files:**
- Create: `reference/study/content/{C1,C2,C6,C7,D1,C3,R1,P4,P1,P2,F1}.html`
- Test: `reference/study/test_study.py`

**Interfaces:**
- Produces: 각 파일은 `<article data-id="<ID>" data-title="<짧은 제목>" data-group="1|2|3|4">` 하나, 안에 `<section data-sec="...">`들. 수식은 `<span class="tex" data-tex="...">`(인라인) / `<div class="tex display" data-tex="...">`.

- [ ] **Step 1: 테스트 작성** — `test_content_fragments`: 11개 파일 존재, 각 파일 article 1개·data-id 일치, `meta, summary, problem, data, method, findings, limits, links` 섹션 존재·순서 유지, `links` 섹션에 `href` ≥ 1, 본문(links 제외)에 금지어 `우리 프로젝트`, `편의점`, `본선`, `연습 데이터`, `방법론_확정` 없음.
- [ ] **Step 2: 실행해 실패 확인** — `python -I reference/study/test_study.py` → FAIL (파일 없음)
- [ ] **Step 3: 조각 작성** — 카드 + 해설을 읽고 Global Constraints 규칙대로 재구성.
- [ ] **Step 4: 통과 확인** — 같은 명령 → content 테스트 PASS

### Task 2: 템플릿 + 빌드

**Files:**
- Create: `reference/study/template.html`, `reference/study/build.py`
- Output: `reference/선행연구_스터디.html`
- Test: `reference/study/test_study.py` (추가)

**Interfaces:**
- Consumes: Task 1 조각
- Produces: `build(content_dir: Path, template: Path, out: Path) -> None`. 템플릿의 `<!--ARTICLES-->`를 조각으로 대체, `<!--NAV-->`를 분류별 목록으로 대체.

- [ ] **Step 1: 테스트** — `test_build`: 출력에 `data-id` article 11개, nav 항목 11개, ①~④ 그룹 제목, KaTeX `<script src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/`
- [ ] **Step 2: 실패 확인**
- [ ] **Step 3: 구현** — 레이아웃: 왼쪽 목록(분류별), 오른쪽 선택된 논문 한 페이지만 표시, 해시(`#C1`)로 선택 유지. 라이트/다크 대응.
- [ ] **Step 4: 통과 확인** — `python -I reference/study/test_study.py` 전부 PASS

### Task 3: 편집 기능

**Files:**
- Modify: `reference/study/template.html` (편집 JS·툴바)

**Interfaces:**
- 저장 형식: IndexedDB `study-notes` / store `articles` / key = ID, value `{html, ts}`. 파일에 굳힐 때 `<meta name="study-saved" content="<ts>">` 기록. 로드 시 IndexedDB ts > meta ts일 때만 IndexedDB 적용.

- [ ] **Step 1: 구현** — 편집 토글(contenteditable), 이미지 삽입(붙여넣기·드래그·파일 버튼 → data URL `<img>`), 입력 후 1초 디바운스 자동 저장, "파일에 저장"(showSaveFilePicker → 없으면 Blob 다운로드), "이 논문 원래대로".
- [ ] **Step 2: 빌드** — `python -I reference/study/build.py`
- [ ] **Step 3: 브라우저 확인** (내장 브라우저, file://)
  1. 목록에서 C7 클릭 → C7 페이지만 표시, 수식 렌더
  2. 편집 → 문장 수정 → 새로고침 후 유지
  3. 편집 모드에서 수식이 TeX 원문으로 보이고, 끄면 다시 렌더
  4. 이미지 삽입 후 새로고침 유지, 저장 실패 시 경고 배너
  5. showSaveFilePicker 없는 경우 다운로드 경로 동작(JS로 함수 제거 후 확인)
  6. "원래대로" 후 원본 복원
