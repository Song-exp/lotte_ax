# 롯데홈쇼핑 프로모션 시뮬레이터 — 실행·인계 문서

> 프로젝트 개요는 [README](../README.md). 공개 저장소에는 원천 데이터와 대시보드 데이터 파일(`dist/*-data.js`)이 포함되어 있지 않다. 아래의 "데이터 파일이 저장소에 들어 있어"는 팀 내부 저장소 기준 설명이다.

세븐일레븐 2025 POS로 혜택별 인과효과를 추정하고, MD용 대시보드와 에이전트 설계로 연결한 프로젝트다. 진행 상황은 [작업현황](작업현황.md), 실험 결과는 [실험결과 기록](실험결과_기록.md)에 있다.

**홈쇼핑 본선 데이터**의 전처리·EDA, 채널별 모델 선택, 프로모션 증분 검증, TV 시연 모델 빌드는 [전처리부터 최종 모델까지](../data/processed/homeshop/홈쇼핑_전처리부터_최종모델까지.html)에 정리했다. 0~3단계 원천 점검 결과는 [홈쇼핑 EDA 보고서](../data/processed/homeshop/홈쇼핑_EDA_보고서.html)에 있다. 챌린지 원천과 해당 HTML은 팀 로컬의 `data/`에 보관한다. 저장소를 새로 받은 경우 압축을 푼 원천을 `data/raw/홈쇼핑_AX_Challenge_데이터/`에 둔 뒤 다음 명령을 프로젝트 루트에서 순서대로 실행한다.

```powershell
.venv/Scripts/python.exe tools/profile_homeshop_raw.py
.venv/Scripts/python.exe tools/check_homeshop_integrity.py
.venv/Scripts/python.exe -m src.homeshop_panel
.venv/Scripts/python.exe tools/homeshop_design_eda.py
.venv/Scripts/python.exe tools/homeshop_outcome_eda.py
.venv/Scripts/python.exe tools/homeshop_order_flow.py
.venv/Scripts/python.exe tools/build_homeshop_eda_report.py
```

## 실행

1. **환경.** Python 3.13.

   ```bash
   uv venv --python 3.13
   uv pip install -r requirements.txt
   ```

2. **원천 데이터.** `data/raw_convenience/`에 아래 파일을 넣는다. `data/`는 git에 올리지 않는다.
   - `pos_data_food_final_상품단위변환전.parquet` (POS, 약 2.4GB)
   - `B5_MNM_DATA.xlsx`
   - `B4_ITEM_DV_INFO.csv`
   - `B3_OLN_ODR_DLVR.csv`
   - `A7_NP_ITEM_INFO.csv`

3. **전체 실행.** 아래 순서로 돈다.
   - 06 → 07 → 08 노트북
   - 추천 검증 → 방법론 점검 → 방법론 개선 실험
   - 대시보드 데이터 내보내기

   ```bash
   .venv/Scripts/python.exe tools/run_pipeline.py                 # 처음부터
   .venv/Scripts/python.exe tools/run_pipeline.py --from 08       # 중간부터
   .venv/Scripts/python.exe tools/run_pipeline.py --with-optional # 일회성 실험 스크립트까지
   ```

   - **캐시.** 중간 결과는 `data/processed/`에 캐시된다. POS 집계는 원본 크기·수정 시각·코드 해시가 같으면 다시 계산하지 않는다. B5 엑셀 변환(`b5_raw.parquet`)과 상품별 첫·마지막 판매일은 파일이 없을 때 자동으로 만든다.
   - **`--with-optional`이 더 돌리는 것.** 시간대 피처, 소비자 인터뷰 가설, 같은 SKU 비교, 2차 검증, 모델 개선 후보, 원가 비율 피처 제외, 증정분 복원 민감도, 추가 실험(G1~G5, D1~D4). [실험결과 기록](실험결과_기록.md)의 5~8장, 12.1, 3장 E4의 민감도, 14장이 이 스크립트들의 결과다. 추가 실험은 `tools/extra_experiments.py g2 d3`처럼 골라서 돌릴 수도 있다.
   - **파이프라인에 없는 것.** `tools/review_checks_*.py`는 [실험 검토 기록](실험_검토기록.md)의 확인 계산이다. `tools/supplier_share.py`는 유형별 협력사 분담률을 재는 스크립트이고, 결과는 `config/supplier_shares.json`에 이미 들어 있다. 필요할 때 따로 돌린다.
   - **노트북.** 07·08은 `tools/build_notebook_07.py`, `tools/build_notebook_08.py`가 만든다. 코드를 고쳤으면 빌더를 먼저 돌린다. 저장소의 노트북은 실행 결과가 들어 있는 상태다.
   - **05 EDA 노트북.** 설계 판단 기록용이다. 별도 EDA 캐시가 필요해 파이프라인에 넣지 않았다.

4. **대시보드.** `dashboard/md-promo-site/dist/index.html`을 브라우저로 연다(정적 파일).

5. **에이전트(챗봇).** 대시보드에 채팅 창을 붙이는 서버다. 원천 데이터와 패키지 설치 없이 돈다(표준 라이브러리만 쓴다).

   ```bash
   python -m agent.server --port 8000     # http://127.0.0.1:8000 을 연다. 오른쪽 아래 버튼이 채팅 창이다
   ```

   - **Python.** 3.13에서 확인했다. 분석 환경의 `.venv/Scripts/python.exe`로 실행해도 된다.
   - **LLM 키.** `.env.example`을 `.env`로 복사해 `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MODEL`을 넣는다. `.env`는 git에 올리지 않으므로 받는 쪽에서 새로 만든다. 키가 없으면 채팅 창은 데모 방식(규칙으로 질문을 읽음)으로 뜬다.
   - **패키지.** Claude를 쓸 때만 `agent/requirements.txt`를 설치한다. 그 밖의 공급자는 설치할 것이 없다.
   - **외부에 열 때.** `.env`의 `INVITE_CODES`를 반드시 넣는다. 비우면 로그인 없이 열린다. 서버에 올리는 순서는 [에이전트 배포 절차](에이전트_배포_절차.md)에 있다.
   - **대화 기록.** 서버를 띄우면 `agent/chat_log.sqlite`가 생긴다. git에 올리지 않는다.

6. **테스트.** pytest 없이 돈다.

   ```bash
   python tests/run_agent_tests.py                              # 에이전트 48개
   .venv/Scripts/python.exe tests/run_agent_tests.py analysis   # 분석 쪽 25개
   ```

   - 둘 다 원천 데이터 없이 돈다. 2026년 11월 23일에 저장소를 새로 받은 빈 폴더에서 모두 통과하는 것을 확인했다.
   - 에이전트 테스트 중 3개는 대시보드 코드를 직접 돌려 대조하므로 Node가 필요하다. 없으면 건너뛴다.

## 인계

이 저장소를 처음 받아 이어서 작업할 때 필요한 것이다.

### 받기

- 작업 브랜치는 `eda-study-pages`다. `main`에는 초기 커밋만 있다.

  ```bash
  git clone https://github.com/Song-exp/lotte_ax.git
  cd lotte_ax
  git checkout eda-study-pages
  ```

- 원천 데이터는 git에 없다. "실행" 2번의 파일 5개를 따로 받아 `data/raw_convenience/`에 넣는다.
- `tools/run_pipeline.py --with-optional`을 한 번 돌리면 06~08 노트북, 검증 스크립트, 추가 실험, 대시보드 데이터가 다시 만들어진다. 캐시가 없는 빈 폴더에서 26분 걸렸다(Windows, 메모리 64GB). 무거운 실행이라 다른 실행과 겹치지 않게 하나씩 돌린다.
- 맥·리눅스에서는 `.venv/Scripts/python.exe` 대신 `.venv/bin/python`을 쓴다.
- 대시보드는 데이터 파일이 저장소에 들어 있어 원천 데이터 없이도 열린다.
- **빈 폴더 재현을 확인했다.** 2026년 11월 23일에 커밋 `cc120bd`를 새로 받아 원천 파일 5개만 넣고 `tools/run_pipeline.py --with-optional`을 돌렸다. 15단계가 오류 없이 끝났고, 대시보드 데이터 약 19만 개 값이 저장소와 같았다. 06~08 노트북의 출력도 같고, 06·07에 캐시를 새로 만들 때의 진행 문구만 더 찍힌다.
- 패키지를 새로 설치하는 과정(`uv pip install`), 메모리가 작은 PC, 맥·리눅스는 확인하지 않았다.
- `data/processed/`의 `output.md`, `numbers.md`는 당시 출력을 따로 저장한 것이라 파이프라인을 돌려도 다시 생기지 않는다.
- 에이전트와 테스트는 원천 데이터 없이 돈다("실행" 5·6번). 이 둘은 빈 폴더에서 확인했다.

### 읽는 순서

| 순서 | 문서 | 볼 것 |
| --- | --- | --- |
| 1 | 이 문서 | 실행 방법, 파이프라인이 돌리는 것과 돌리지 않는 것 |
| 2 | [작업현황](작업현황.md) | 전체 진행 상황 |
| 3 | [실험결과 기록](실험결과_기록.md) | 실험별 결과. 14장이 추가 실험(G1~G5, D1~D4)이다 |
| 4 | [실험 검토 기록](실험_검토기록.md) | 0.2의 코드 수정 11건, 0.3의 수정 전후 수치, 9장의 결정 기록 |
| 5 | [본선 기획·OT](기획안.md), [본선 분석계획](본선_분석계획.md), [실행계획](본선_실행계획.md), [가설 검증계획](홈쇼핑_가설과_인자.md) | 사업 질문과 평가 기준 → 관측 지표·비교 방법 → 단계별 산출물 → H1~H18의 검증 범위 |
| 6 | [홈쇼핑 전이·재보정](홈쇼핑_전이_재보정.md), [추가 실험 계획](추가_실험계획.md) | 편의점 수치를 홈쇼핑 기본값으로 쓰는 방식, 추가 실험의 설계와 하지 않은 것 |
| 7 | [에이전트 설계](에이전트_설계.md), [구조 검토](에이전트_구조_검토.md), [설계 고민거리](에이전트_설계_고민거리.md), [배포 절차](에이전트_배포_절차.md) | 챗봇의 흐름과 검증 규칙, 빠진 것과 반영 상태(6장), 실제 데이터가 온 뒤 정할 것, 서버에 올리는 순서 |

### 이어서 작업할 때

- **07·08 노트북은 직접 고치지 않는다.** `tools/build_notebook_07.py`, `tools/build_notebook_08.py`를 고치고 빌더를 돌린 뒤 `tools/run_pipeline.py --from 07`을 실행한다. `.ipynb`를 직접 고치면 다음 빌드 때 사라진다.
- **수치가 바뀌면 문서도 고친다.** 실험결과 기록의 해당 장을 고치고, 실험 검토 기록 0.2에 수정 번호를, 0.3에 전후 수치를 남긴다.
- **이미 정한 것은 실험 검토 기록 9장에 있다.** 수량은 돈 낸 수량으로 센다, 협력사 분담률은 유형별 값을 대표 기준으로 쓴다, 08의 원가 비율 피처는 유지한다, 기온 실험(D5)은 하지 않는다 등이다.
- **본선 합성데이터.** [원천 매핑](홈쇼핑_원천_매핑.md)과 [지원 범위](홈쇼핑_지원범위.md)를 확인하고 각 실험에 필요한 변수가 관측되는 범위에서 실행한다. 계획 변경은 본선 분석계획 6장에 날짜와 사유를 적는다.
- **대시보드 코드(`dist/compare.js`, `dist/app.js`)의 함수 이름과 `model-data.js`의 키는 바꾸지 않는다.** 에이전트(`agent/`)가 같은 계산을 맞춰 쓰고, `tests/test_agent_parity.py`가 두 계산을 대조한다.
- **대시보드 계산식을 바꾸면 `agent/tools.py`도 같은 식으로 맞춘다.** 맞추지 않으면 화면과 챗봇의 숫자가 갈라지고, `tests/test_agent_parity.py`가 실패한다.
- **에이전트의 판정 규칙은 두 곳에 있다.** `agent/verify.py`의 `judge`와 `dist/chat.js`의 `chatJudge`다. 함께 고친다. `tests/test_agent_chat.py`가 둘을 대조한다.
- **프롬프트를 고치면 `agent/prompts.py`의 `VERSION`을 올린다.** 턴 기록에 남아 평가 결과를 버전끼리 비교할 수 있다.
- **LLM 키를 넣으면 먼저 `python -m agent.evals.run`을 돌린다.** 질문을 제대로 읽는 비율과 고정 틀 답변으로 바뀌는 비율이 나온다.
- **추가 실험은 골라서 돌릴 수 있다.** `tools/extra_experiments.py g2 d3`처럼 쓴다. 실험마다 난수를 새로 시작하므로 어떤 실험을 함께 돌리든 값이 같다.

### 따로 관리하는 것과 남은 일

- **에이전트에서 남은 것.** `agent/`는 [에이전트 설계](에이전트_설계.md)를 따른다.
  - 실제 LLM을 호출해 본 적이 없다. 모든 확인은 대본대로 답하는 가짜 LLM으로 했다.
  - [배포 절차](에이전트_배포_절차.md)를 실제 서버에서 실행해 본 적이 없다.
  - 평가 세트(`agent/evals/questions.json`) 26개는 초안이다. MD가 실제로 묻는 질문으로 바꿔야 한다.
  - 만들지 않은 것은 MD별 접근 통제, 홈쇼핑 반품률과 본선 증가율 갱신, 행사 중 물량 다시 잡기(대시보드에는 있다)다. 반영 상태는 [구조 검토](에이전트_구조_검토.md) 6장에 있다.
- **분석 쪽 테스트.** `tests/test_causal_*.py`, `tests/test_proxy_experiments.py`, `tests/test_eda_integrity.py`다. "실행" 6번의 실행기로 돌린다.
- **배포 사이트.** Codex 앱의 호스팅 기능으로 올린다(`dashboard/md-promo-site/.openai/hosting.json`). 2026년 11월 23일 기준으로 배포본은 수량 기준을 바꾸기 전의 수치다. 배포본에는 채팅 창도 없다. 다시 올리면 데모 방식 채팅이 함께 올라가고, LLM이 읽는 에이전트 방식은 서버가 따로 있어야 한다.
