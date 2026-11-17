# [F1] Chronos-2: From Univariate to Universal Forecasting

| | |
| :--- | :--- |
| 🔗 **출처** | `reference/papers/sota/F1_Chronos-2_2510.15821.pdf` · arXiv:2510.15821v1 (2025-10-17) · 코드 github.com/amazon-science/chronos-forecasting (p.1) |
| 🏷 **유형** | 기술문서 (Amazon/AWS Technical Report, 동료심사 전) |
| 🔍 **확인 수준** | 부분 확인 (본문 §1–6 pp.1–14 정독, App. A Table 6, App. B Table 7–8·Fig 9·Fig 11, Table 10–11 (p.31) 확인 / Fig 12–19 pairwise plot pp.23–30 및 Table 9 미확인 · pdftoppm 부재로 PDF 렌더 불가 → pypdf 텍스트 추출본으로 읽음, 막대그래프 수치는 텍스트 좌표로 판독) |
| 📅 **연도** | 2025 |
| 🎯 **우선순위** | 🔥필독 (과제 (a) 무프로모션 baseline 수요예측의 1순위 후보) |

## ❓ 문제
기존 사전학습 시계열 모델(Chronos-Bolt, TimesFM-2.5, TiRex, Sundial, Moirai-2.0 등)은 대부분 **단변량만** 처리하고 공변량을 무시한다 (Table 1, §2 p.4).
소매 수요는 프로모션, 에너지 수요는 날씨에 좌우되는데 (§1 p.1–2), 공변량 지원 모델(Moirai-1, Toto, COSMIC, TabPFN-TS)도
known covariate·categorical covariate·다변량 target 중 일부만 지원하거나 O(V²) 메모리로 확장성이 낮다 (Table 1, §2 p.4).
선행 실증 분석에서도 다변량/공변량 모델링 이득이 미미했다고 지적 (§2 p.4).
→ 단변량·다변량·공변량(과거전용/미래기지, 실수/범주형) 예측을 **zero-shot 단일 모델**로 처리하는 것이 목표.

## 📊 데이터
- **학습**: 실데이터 단변량 23종 (M4, Electricity, Wiki, Buildings 900K, Cloud Ops trace 등; Table 6 p.20) + 합성 TSI·TCM 단변량 (§4.1).
  **다변량·공변량 능력은 전부 합성데이터**에서 학습 — AR/ETS/TSI/KernelSynth 생성기에 "multivariatizer"(동시점 변환, lead-lag·cointegration)로 의존성 주입, 일부 변량을 무작위로 known covariate로 지정 (§4.2 p.7–8). 소매 판매 실데이터는 학습셋에 없음 (Table 6).
- **평가**: fev-bench 100 task (단변량 32 / 다변량 26 / 공변량 42; §5.2 p.11), GIFT-Eval 97 task·55 dataset (p.10), Chronos Benchmark II 27 task, 평균 이력 <300 step (p.10).
- **소매 사례 17 task** (Table 11 p.31): Favorita Store Sales(1,579 series), Favorita Transactions, M5(30,490 series, known cov 8개), Rohlik Orders/Sales, **Rossmann (1,115 series, W: H=13, known cov 4 / D: H=48, known cov 5)**, Walmart(2,936), Hermes(10,000). 일/주/월 빈도, 롤링 윈도 W=1–10.
- 분할: 각 벤치마크의 시계열 끝 구간 holdout (fev-bench 프로토콜, Shchur et al. 인용, p.9). fev-bench 데이터는 학습에 미사용 (p.9). GIFT-Eval은 **학습 구간 일부 중복** 인정 (p.10).

## 🛠 방법
- **입력 구성**: 과거 V=[target, covariate] (T step) + 미래 W (H step). W에서 known covariate만 실제 값, target·past-only covariate는 결측 처리 (§3.1 p.4, Table 2 p.7). 범주형 공변량은 단일 target이면 **target encoding**, 다변량 target이면 ordinal encoding (§3.1).
- **Robust scaling**: 과거 구간 평균·표준편차로 표준화 후 sinh⁻¹ 변환 — 이상치·분산 안정화 (Eq.1–2, p.4–5). 예측 후 역변환 (Eq.5 p.6).
- **Tokenization**: 각 차원마다 time index(−T/C … (H−1)/C)·mask(관측=1) 메타피처 추가 → 비중첩 patch → residual net으로 임베딩. context와 future 사이 REG 토큰 (§3.1 p.5, Eq.3).
- **아키텍처**: T5 encoder 기반 encoder-only. 블록마다 **time attention**(시계열 내부, RoPE) ↔ **group attention**(같은 group ID 시계열 간, 같은 patch index에서, 위치임베딩 없음) 교대 (§3.2 p.5–6, Fig 1).
  group = 단일 시계열 / 메타데이터 공유 시계열 묶음(cross learning) / 다변량의 변량들 / target+공변량 (p.5).
- **출력**: 21개 quantile {0.01, 0.05, 0.1, …, 0.9, 0.95, 0.99} direct multi-step (§3.2 p.6). 학습 손실 = quantile loss, target 차원에만 계산 (Eq.4 p.6).
- **학습**: 1단계 context 2,048 → 2단계 context **8,192**로 확장 + 출력 patch 수 증가 (§3.3 p.6). 기본 모델 120M 파라미터, small 28M (§5.1 p.8, §5.4 p.14).
- **추론 모드**: univariate(그룹 개별) / multivariate / covariate / **full cross learning**(배치 전체를 한 그룹) (§3.4 p.6–7). 본 벤치마크 결과는 full cross learning 모드 (§5.2 p.11).

## ⭐ 핵심 발견
- **fev-bench SQL 기준 1위**: 평균 win rate 90.7%, skill score 47.3% (vs TiRex 80.8/42.6, TimesFM-2.5 75.9/42.3), 실패 0건 (Table 3 p.8). 상위 모델 대비 pairwise 95% CI가 50%·0%를 포함하지 않음 (Fig 2 p.9). MASE·WQL 기준도 1위 (Table 7–8 p.21).
- **공변량 이득이 가장 큼**: fev-bench 공변량 subset(42 task)에서 Chronos-2 univariate 모드 40.0 → ICL 47.0 skill score, 2위 TabPFN-TS 39.9 (Fig 4b p.11). 다변량 subset은 ICL 이득이 미미 (Fig 4a, §5.2 p.11–12) → **이득의 원천은 다변량 구조가 아니라 known covariate 활용**.
- **소매 17 task**: WQL skill score Chronos-2 univariate 44.3 → ICL 48.6, TabPFN-TS 42.1, TiRex 39.8 (Fig 5b p.12; 막대 수치 텍스트 판독). WAPE 기준 31.6 → 37.0, TabPFN-TS 27.4 (Fig 11b p.22).
- **Rossmann 사례**: promo·holiday·open을 known covariate로 넣으면, 단변량 예측은 거의 평탄+넓은 불확실성인 반면 ICL 예측은 프로모션 기간 매출 급등을 따라감 (Fig 7 p.13, §5.3) — 단, ICL 이득이 **가장 큰 task를 골라 보여준 것** (p.12 마지막 문단).
- **짧은 이력에서 cross learning 효과**: 이력 짧은 Chronos Benchmark II에서 univariate 44.0 → ICL 46.6 (Fig 3c p.11). 신규 품목/짧은 이력 SKU에 유리.
- **Ablation**: 28M small 모델은 GIFT-Eval에서 약 1%p만 낮고 추론 ~2배 빠름 (§5.4 p.14, Fig 8a); 합성데이터만으로 학습해도 소폭 하락 (Fig 8b); 8K context 후학습은 고빈도·장주기 데이터에서 이득 (Fig 8c).
- **비용**: A10G 1장에서 ~300 series/s (batch 1,024, context 2,048, H=64 기준; p.3 각주). fev-bench median runtime 3.6s (Table 3). 메모리 O(V), V=target+공변량 수 (Table 1).

## ▶ 적용
1. **(a) baseline 수요예측 1차 후보로 채택**: 단위 = 품목×점포×일 (또는 주). known covariate로 `promo_flag`, `promo_type`(18종 범주형 → 모델 내부 target encoding, §3.1), 요일·공휴일, 가격(할인 후 단가)을 넣고, **무프로모션 반사실 = 미래 known covariate의 promo_flag=0, 정상가로 바꿔 예측**.
   패키지: `chronos-forecasting`(GitHub, p.1)의 Chronos-2 파이프라인 또는 AutoGluon-TimeSeries(감사의 글 p.14에 언급). 정확한 API명(`Chronos2Pipeline`, `predict_df` 등)은 설치 후 확인할 것.
2. **반사실은 "pre-period-only context"로 만든다**: 프로모션 기간 반사실은 promo 시작 직전까지만 context로 주고 promo=0으로 H step 예측 (= interrupted time series식 baseline). promo 기간 실매출이 context에 들어가면 안 됨.
3. **신뢰성 진단 3종을 반드시 플롯**:
   - (i) **placebo backtest**: 실제 프로모션이 없던 구간에 가짜 시작일을 찍어 "예측 vs 실측" 차이 분포를 그림 → 0 주변이어야 baseline 신뢰. 이 분포의 폭이 lift 추정의 최소 검출 가능 효과.
   - (ii) **coverage plot**: 비프로모션 holdout에서 10–90% 구간의 실측 포함률 (21 quantile 출력, §3.2 활용).
   - (iii) 동일 holdout에서 SeasonalNaive / LightGBM(공변량 동일) 대비 WQL·WAPE — 논문 비교는 다른 foundation model 위주라 우리 데이터의 tree baseline 대비는 직접 확인 필요.
4. **반사실 예측차 = 인과효과로 보고하지 않는다**: lift = 실측 − Chronos-2 반사실은 "기술통계적 증분 후보"로만 쓰고, 카드할인 vs 사은품 순효과는 **staggered DID (Callaway–Sant'Anna, `csdid`/`did` 패키지) 또는 DML (`econml` `LinearDML`/`CausalForestDML`)**로 따로 추정. Chronos-2 반사실은 DID/DML의 **결과변수 잔차화(baseline 차감)용 피처** 또는 sanity check로만 사용.
5. **그룹 설계**: 같은 점포 내 동일 카테고리 품목을 한 group으로 묶어 cross learning (§3.4, p.5 "shared source or metadata") → 단, 동일 그룹 내 다른 품목의 프로모션(카니발라이제이션)이 섞이므로, 반사실 예측 시 **대상 품목만 promo=0으로 바꾼 버전과 그룹 전체를 0으로 바꾼 버전 둘 다** 산출해 차이를 비교.
6. **스케일 계획**: 73M POS 행을 품목×점포×일로 집계 후 시계열 수 N 산출 → 300 series/s(p.3 각주) 기준 예상 시간 계산. GPU 없으면 28M small 모델(§5.4)로 CPU 추론 먼저 시도. 일 단위면 8,192 context(§3.3)는 22년 분량이라 길이 제한은 사실상 비구속.

## ⚠️ 한계
**저자 인정**
- 공변량은 수치·범주형만 지원, 텍스트 등 멀티모달은 미지원 (§6 p.14).
- GIFT-Eval은 학습 구간 일부 중복 — 엄밀 zero-shot이 아님 (p.10). 합성 전용 모델은 fev-bench에서 격차가 더 큼 (§5.4 p.14).
- 다변량 ICL 이득은 제한적 (§5.2 p.11–12).

**내가 본 것**
- **예측 ≠ 인과효과**: 모델은 문맥 내 promo 공변량과 매출의 **연관**을 이용할 뿐, 개입(do(promo=0)) 하의 반사실 정확도를 검증한 실험이 전혀 없다. 평가는 전부 관측된 미래와의 오차 (§5, Table 3–5). 공변량을 바꿨을 때의 예측 변화(= 암묵적 효과 추정)의 타당성은 미검증.
- **교란**: 우리 데이터는 MD가 잘 팔릴 품목·시기를 골라 프로모션 → context 내 promo 기간 매출 상승에는 선택효과가 섞여 있고, 모델은 이를 그대로 promo 효과로 흡수한다. 합성 학습데이터에서 known covariate가 "무작위로 지정"(§4.2 p.8)되었다는 것은 교란 구조를 학습한 적이 없다는 뜻이기도 하다.
- **사전 효과·사후 효과**: 프로모션 전 구매 보류, 종료 후 pull-forward 하락이 context에 섞이면 baseline이 왜곡된다. 논문은 이 문제를 다루지 않음.
- **사례 선택 편향**: Rossmann·EPF-DE 그림은 "ICL 이득이 가장 큰 task" 선택 (p.12). 소매 17 task 평균 이득(Fig 5b)이 더 정직한 수치.
- **비교 대상 범위**: task-specific 모델(LightGBM, TFT 등)은 비교에서 제외하고 선행연구로 대체 (p.8–9). M5류 소매 경연에서 강한 GBDT 대비 우위는 이 논문으로 확인 불가.
- 시드/분산: 단일 모델 결과, bootstrap CI는 task 재표본 기준 (Fig 2) — 학습 seed 변동은 미보고.
- 공변량이 **배치 내 변량 수에 선형 메모리**(Table 1)지만, 품목 수천 개 × 점포 수천 개를 full cross learning으로 한 그룹에 넣는 실제 한계(그룹 크기 상한)는 논문에 명시 없음.
- 라이선스·가중치 공개 조건은 논문에 명시 없음 → 저장소에서 확인 필요.
- 막대그래프 수치는 PDF 텍스트 좌표로 판독한 값 (렌더 불가) — 인용 전 원본 그림으로 재확인 권장.

## 🚫 적용 가능성
**조건부** — (a) baseline 예측기로는 **가능**, (b)–(c) 인과 순효과·CATE의 근거로는 **불가**.
- **연습 데이터 대조**: 품목×점포×일 집계 시 target=판매수량, known covariate=프로모션 기간(시작/종료가 마스터에 있어 미래값 확정 가능)·18 promo type·가격·달력으로 입력 요건 충족 (Table 2 p.7). 고객 ID 부재는 이 모델과 무관(시계열 단위만 필요). context 상한 8,192 (§3.3)은 일 단위에서 비구속. 단, **프로모션 비무작위·시차 시작** 때문에 promo=0 반사실은 교란된 연관을 반영 → placebo backtest를 통과한 품목군에서만 baseline으로 쓰고, 효과 추정은 staggered DID/DML이 담당.
- **본선 대조**: 홈쇼핑은 방송 슬롯 단위로 시계열이 불규칙·짧을 수 있음 → cross learning(Fig 3c 짧은 이력 이득)으로 완화 가능하나, 카드할인율(연속)·사은품 유형(범주)을 known covariate로 넣어 얻는 예측 차이는 여전히 인과효과 아님. 고객 단위 이질효과(CATE)는 시계열 모델 범위 밖 → `econml` CausalForestDML 등 별도. RCT 로그가 주어지면 Chronos-2 baseline은 분산 감소용 공변량(CUPED류)으로 활용 가능.
