# 선행연구 INDEX — 프로모션 시뮬레이터

> 탐색일: 2026-11-13 · 기준: 최신순 / SOTA / 기획안 파이프라인 단계별 적용 가능성
> 2026-11-15 C2·C6·C7·R1 카드 추가 → 총 12편. [방법론 종합](../../../docs/방법론_확정.md)
> 2026-11-13 정독 카드 8편 작성(C1·C3·P1·P2·P4·F1·A2·D1). PDF: `../sota/`
> **나머지 행은 탐색 단계 결과다.** 개별 카드(`<id>_<title>.md`)는 원문 정독 후 작성한다.
> 확인 수준: `초록만` = arXiv 초록 페이지 직접 확인 / `검색 요약` = 원문·초록 미확인(검색 스니펫만)

**판정 기준 제약**
- 연습(현재): 편의점 POS 집계(상품×점포×시각), **고객 ID 없음**, 행사는 비무작위(MD 선정), 행사유형 18종(할인·N+1 증정·콤보), 원가·정산방식 있음
- 본선(예상): 홈쇼핑 — 카드할인(연속형 강도) / 사은품(이산형), 고객·방송 단위 데이터 가능성, RCT 로그 존재 여부 불명

---

## ① 인과효과 식별 (행사 순수효과)

| ID | 제목 | 연도 | 확인 수준 | 우선 | 한 줄 요지 | 적용 가능성 |
|---|---|---|---|---|---|---|
| C1 | Doubly Robust Estimation of Treatment Effects in Staggered DiD with Time-Varying Covariates (Deng & Kang, arXiv 2603.04080) | 2026 | 부분 확인(§1–6, 보충 B.1–2·C.2) | 🔥 | 처치 시점이 다른 staggered DiD에서 AIPW/AIVW 이중강건 추정, 시변 공변량 허용 | **조건부** — 흡수적 처치 가정 → on/off 편의점 행사는 첫 회차/event window로 절단. 가격·할인율은 공변량에서 제외. 본선 연속 할인율·다범주 사은품은 범위 밖. 카드: `C1_DR_Staggered_DiD.md` |
| C2 | Callaway & Sant'Anna, DiD with Multiple Time Periods (arXiv 1803.09015) | 2021 | 부분 확인(§1–6·App.A–B, Fig 미확인) | 🔥 | staggered DiD 표준. TWFE 음수가중 문제 회피, DR 추정 | **조건부** — 흡수적 처치 가정 → 첫 클린 onset으로 재정의, 대조군도 28일 무행사, 공변량은 사전값만, 유형별 이진 추정. 카드: `C2_Callaway_SantAnna.md` |
| C6 | DiD Estimators of Intertemporal Treatment Effects (de Chaisemartin & D'Haultfœuille, arXiv 2007.04267) | 2020–26 | 부분 확인(본문·WA §1–2) | 🔥 | 비흡수·비이진 처치의 첫 전환 기준 event-study, status-quo 대조 | **조건부** — 교차검증용. 28일 규칙은 이월효과 ≤4주 가정, 중분류 클러스터·비모수 추세. 카드: `C6_dCDH_Intertemporal.md` |
| C7 | Stacked Difference-in-Differences (Wing, Freedman & Hollingsworth, NBER 32054) | 2024 | 부분 확인(§1–7·App.A) | 🔥 | 하위실험 쌓기 + 대조군 보정 가중치로 trimmed aggregate ATT 식별 | **조건부 → 주 추정량 채택** — 반복 onset 허용, 고정 창 필수. 카드: `C7_Stacked_DiD.md` |
| C3 | Double ML to Estimate Effects of Multiple Treatments and Their Interactions (arXiv 2505.12617) | 2025 | 부분 확인(전문 텍스트, Fig 미확인) | 🔥 | 혼합형(이진·범주·연속) 다중 처치 + **상호작용 효과**를 DML로 추정, 점근분포 제공 | **조건부** — 할인·증정이 같은 품목·기간에 겹친 표본이 충분할 때만. 본선 카드할인×사은품 구조와 정합. CATE는 불가. 카드: `C3_DML_Multiple_Treatments.md` |
| C4 | Estimating Marketing Component Effects: DML from Targeted Digital Promotions (Marketing Science, doi 10.1287/mksc.2022.1401) | 2023 | 검색 요약 | 📖 | 프로모션 구성요소(할인·사은품 등)별 효과를 DML로 분리 | **조건부** — 개인 타깃팅 로그 전제. 본선에 고객 단위 데이터가 오면 가장 직접적 레퍼런스. 원문 접근(403) 필요 |
| D1 | Causal Machine Learning for Promotions (DoorDash, 로컬 PDF) | — | 원문 정독(Fig 1–2 미확인) | 🔥 | 사은품=discrete arm, 할인 깊이=continuous DML; DML이 out-of-sample Qini 최고(Table 1) | **조건부** — 식별이 무작위 holdout 의존. 연습은 staggered DID 우선, DML은 이질성 탐색용. 본선 구조와 거의 1:1. 카드: `D1_DoorDash_Causal_ML_Promotions.md` |
| C5 | Counterfactual Demand Forecasting for Retail Promotions Using Bayesian Causal Forests (Bar, SSRN 5981034) | 2025 | 검색 요약 | 📖 | BCF로 프로모션 HTE + 신뢰구간 있는 반사실 수요 | **가능** — 기획안의 "불확실성 표시"와 결이 같음. SSRN 접근 차단으로 미확인, 11쪽 프리프린트(비심사) |

## ② 이질적 효과 · 다중/연속 처치 (CATE)

| ID | 제목 | 연도 | 확인 수준 | 우선 | 한 줄 요지 | 적용 가능성 |
|---|---|---|---|---|---|---|
| H1 | Jointly Optimizing Debiased CTR and Uplift for Coupons Marketing — UniMVT (arXiv 2602.12972, CIKM'26) | 2026 | 초록만 | 📖 | 쿠폰 금액(다중값 처치)별 intensity-response 곡선 + propensity 보조과제 + unit uplift 정규화 | **조건부** — 노출 단위 로그 필요. 편의점 연습엔 불가, 본선 카드할인율 곡선엔 아이디어 차용 |
| H2 | Deep Learning of Continuous and Structured Policies for Aggregated HTE (arXiv 2507.05511) | 2025 | 초록만 | 📝 | 연속 강도 + 이산 처치를 합친 정책 변수로 처치효과 랭킹, NN-Naive Bayes 레이어 | **조건부** — 개인 랭킹용. 집계 데이터엔 과함 |
| H3 | Comparison of Meta-learners for Multi-valued Treatment HTE (arXiv 2205.14714) | 2022 | 검색 요약 | 📖 | 다중값 처치에서 T/S/X/DR-learner 비교 | **가능** — 행사유형 18종 → 처치 그룹 묶은 뒤 econml 메타러너로 바로 실습 가능 |
| H4 | Interpretable Multiple Treatment Revenue Uplift Modeling (arXiv 2101.03336) | 2021 | 검색 요약 | 📖 | 정액/정률 등 쿠폰 유형별 매출 uplift를 causal forest로 해석 | **가능** — "유형별 비교" 산출물 형태 참고용 |
| H5 | Benchmarking for Deep Uplift Modeling in Online Marketing (arXiv 2406.00335) | 2024 | 검색 요약 | 📝 | 딥 uplift 모델 벤치마크 | **불가(연습)** — 개인 RCT 데이터 전제. 본선 데이터 형태 확인 후 재판정 |

| R1 | When More Is Less: Base Value Neglect, Bonus Packs vs Price Discounts (Chen et al., J. Marketing) | 2012 | 부분 확인(p.2–13, 초록·Table 1 해독 실패) | 🔥 | 경제적 등가(x% more = x/(1+x) off)에서도 증정 선호, 단 1+1·소폭 할인에선 차이 없음 | **조건부** — gift를 1+1/2+1로 분리, 등가 구간 비교. 메커니즘은 가설로만. 카드: `R1_BonusPack_vs_Discount.md` |
| R2 | Decomposing the Sales Promotion Bump with Store Data (Van Heerde, Leeflang & Wittink, Marketing Science 23(3)) | 2004 | 검색 요약 | 📖 | 행사 bump = 브랜드전환·시점이동·카테고리확장 각 ~1/3 | **조건부** — 잠식·앞당김 지표 해석 프레임. 원문 엠바고로 미확보 |

## ③ 수익 중심 효과 · 예산 최적화

| ID | 제목 | 연도 | 확인 수준 | 우선 | 한 줄 요지 | 적용 가능성 |
|---|---|---|---|---|---|---|
| P1 | FunnelCausalNet: Funnel-aware Joint Conversion-Revenue Uplift for Multi-tier Coupon Allocation (arXiv 2608.11675, CIKM'26) | 2026 | 부분 확인(§1–7·App.A·Table 1–11, Fig 미확인) | 🔥 | 전환확률 × 조건부 금액 분해로 GMV uplift, conformal 불확실성 밴드 + 라그랑주 예산 배분, ΔROI | **조건부** — 식별은 RCT 전제. hurdle 분해·Lagrangian 할당·ΔROI 정의는 이식 가능, 식별은 DID/DML이 담당. 카드: `P1_FunnelCausalNet.md` |
| P2 | CanniUplift: Seller and Incentive Cannibalization in E-commerce Uplift (arXiv 2607.05242, KDD'26) | 2026 | 부분 확인(§1–2, §3.2–3.5, §4, §7) | 🔥 | 혜택이 매출을 셀러 간 이동만 시키는 잠식 + 자연전환 노이즈 분리, 플랫폼 전체 GMV 정합 제약 | **조건부** — 모델은 고객 단위 GMV·redemption 필요. Eq.5 잠식률 분해·카테고리 총량 정합 점검은 점포×카테고리 DID로 이식 가능. 카드: `P2_CanniUplift.md` |
| P3 | Direct Profit Estimation Using Uplift Modeling under Clustered Network Interference (arXiv 2509.01558, RecSys'25 WS) | 2025 | 초록만 | 📖 | 처치 간 간섭(SUTVA 위배) 하에서 AddIPW로 증분 이익 직접 최적화, IPC 결합 | **조건부** — 같은 매장 내 상품 간 간섭 문제 제기용. 시뮬레이션만 있음 |
| P4 | Uplift Modeling with Continuous Treatments: Predict-then-Optimize (arXiv 2412.09232) | 2024 | 부분 확인(§1–6·부록 A–F, Fig 미확인) | 🔥 | 연속 dose-response 추정 → 정수계획으로 자원 제약 배분, 비용 반영 목적함수 | **조건부** — ILP 최적화 단계는 즉시 사용 가능. 예측 단계는 비무작위·좁은 할인율 범위·이산 처치 확장이 조건. 카드: `P4_Continuous_Uplift_PtO.md` |
| P5 | Decision Focused Causal Learning (DFCL) (arXiv 2407.13664, KDD'24) | 2024 | 초록만 | 📖 | 예측·최적화를 결정 손실로 end-to-end 학습, Meituan 배포 | **불가(연습) / 조건부(본선)** — 대규모 개인 단위 + 실험 데이터 전제. 기획안 인용용으로 충분 |
| P6 | IMPACT: Inference-Driven Cost-Effective Incentive Allocation (CML-KDD'25 WS) | 2025 | 검색 요약 | 📝 | 추정→예측→강건 최적화 3단, 예산 제약 | **조건부** — RCT 데이터 전제. "불확실한 조합 후순위" 논리 근거로 인용 |
| P7 | Incremental Profit per Conversion (IPC) (arXiv 2306.13759) | 2023 | 검색 요약 | 📖 | 전환당 증분이익 반응 변환. 미전환 비용 0 가정 | **조건부** — 기획안에 이미 인용. 증정(구매 시 비용 발생)에 맞음, 고정비 별도 처리 필요 |
| P8 | End-to-End Cost-Effective Incentive Recommendation under Budget Constraint (arXiv 2408.11623, RecSys'24) | 2024 | 검색 요약 | 📝 | 동일 uplift라도 이익이 다름을 지적, 예산 제약 end-to-end | **불가(연습)** — 개인 단위 |

## ④ 기본 수요 예측 (반사실 baseline)

| ID | 제목 | 연도 | 확인 수준 | 우선 | 한 줄 요지 | 적용 가능성 |
|---|---|---|---|---|---|---|
| F1 | Chronos-2: From Univariate to Universal Forecasting (arXiv 2510.15821) | 2025 | 부분 확인(§1–6·부록 일부) | 🔥 | 공변량(프로모션·휴일 등 미래 기지 변수) 지원 zero-shot 시계열 FM, 리테일 사례 포함 | **조건부** — 무행사 baseline 예측기로만. promo=0 예측은 인과효과 아님 → placebo 백테스트로 게이트. 카드: `F1_Chronos-2.md` |
| F2 | Hewage et al., Enhancing Demand Forecasting in Retail (J. of Forecasting) | 2025 | 검색 요약 | 📖 | 행사 후 효과 포함 ML vs base-lift 비교 | **가능** — 행사 후 dip(구매 앞당김) 처리 레퍼런스 |
| F3 | The Post-Promotion Dip Puzzle | 고전 | 검색 요약 | 📝 | 점포 집계에선 행사 후 dip이 잘 안 보임, 가구 단위에선 존재 | **가능** — 집계 데이터 한계 설명용 근거 |

## ⑤ AI Agent / 시뮬레이터

| ID | 제목 | 연도 | 확인 수준 | 우선 | 한 줄 요지 | 적용 가능성 |
|---|---|---|---|---|---|---|
| A1 | Causal-Copilot: An Autonomous Causal Analysis Agent (arXiv 2504.13263) | 2025 | 검색 요약 | 📖 | LLM이 인과추론 기법 선택·실행 | **조건부** — 기획안 "승인된 분석 함수만 호출" 구조 근거. 자율 기법 선택은 오히려 피할 것 |
| A2 | Simulation Agent (arXiv 2505.13761) | 2025 | 부분 확인(§1–7 텍스트, Fig 1 미확인) | 📝 | 자연어 what-if → 시뮬레이션 입력 변경·재실행·비교 | **조건부** — 아키텍처 패턴 채택, 단 입력은 타입·범위 검증 시나리오 스키마로, 응답 수치↔tool JSON 대조 검증기는 자체 추가. 카드: `A2_Simulation_Agent.md` |
| A3 | LLM-Based Multi-Agent System for Simulating Marketing/Consumer Behavior (arXiv 2510.18155) | 2025 | 검색 요약 | 📝 | LLM 소비자 에이전트로 할인 프로모션 시뮬레이션 | **불가** — 실데이터 인과추정 대체 불가. 심사에서 근거 약함 |

---

## 기존 보유 PDF (`reference/papers/`, D1 외 미카드)
Causal ML for Promotions(DoorDash) · Estimating marketing causal impact · How causal ML can leverage marketing · Estimating Lost Sales for Substitutable Products · HMM to Detect On-Shelf OOS · Graph neural · Deep learning for new fashion product · Item Recommendation from Implicit Feedback
→ 앞 3편은 ①②와 직결, 정독 대상. 결품 2편은 "행사 중 품절로 lift 과소추정" 보정에 쓸모.
