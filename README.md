# 롯데홈쇼핑 프로모션 시뮬레이터

세븐일레븐 2025 POS로 혜택별 인과효과를 추정하고, MD용 대시보드와 에이전트 설계로 연결한 프로젝트다. 진행 상황은 [작업현황](docs/작업현황.md), 실험 결과는 [실험결과 기록](docs/실험결과_기록.md)에 있다.

## 실행

1. **환경.** Python 3.13.

   ```bash
   uv venv --python 3.13
   uv pip install -r requirements.txt
   ```

2. **원천 데이터.** `data/raw/`에 아래 파일을 넣는다. `data/`는 git에 올리지 않는다.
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
   - **`--with-optional`이 더 돌리는 것.** 시간대 피처, 소비자 인터뷰 가설, 같은 SKU 비교, 2차 검증, 모델 개선 후보, 원가 비율 피처 제외, 증정분 복원 민감도, 추가 실험(G1~G5, D1~D4). [실험결과 기록](docs/실험결과_기록.md)의 5~8장, 12.1, 3장 E4의 민감도, 14장이 이 스크립트들의 결과다. 추가 실험은 `tools/extra_experiments.py g2 d3`처럼 골라서 돌릴 수도 있다.
   - **파이프라인에 없는 것.** `tools/review_checks_*.py`는 [실험 검토 기록](docs/실험_검토기록.md)의 확인 계산이다. `tools/supplier_share.py`는 유형별 협력사 분담률을 재는 스크립트이고, 결과는 `config/supplier_shares.json`에 이미 들어 있다. 필요할 때 따로 돌린다.
   - **노트북.** 07·08은 `tools/build_notebook_07.py`, `tools/build_notebook_08.py`가 만든다. 코드를 고쳤으면 빌더를 먼저 돌린다. 저장소의 노트북은 실행 결과가 들어 있는 상태다.
   - **05 EDA 노트북.** 설계 판단 기록용이다. 별도 EDA 캐시가 필요해 파이프라인에 넣지 않았다.

4. **대시보드.** `dashboard/md-promo-site/dist/index.html`을 브라우저로 연다(정적 파일).
