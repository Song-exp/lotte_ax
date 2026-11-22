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
   - **05 EDA 노트북.** 설계 판단 기록용이다. 별도 EDA 캐시가 필요해 파이프라인에 넣지 않았다.

4. **대시보드.** `dashboard/md-promo-site/dist/index.html`을 브라우저로 연다(정적 파일).
