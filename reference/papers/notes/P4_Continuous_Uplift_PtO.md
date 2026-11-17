# [P4] Uplift modeling with continuous treatments: A predict-then-optimize approach

| | |
| :--- | :--- |
| 🔗 **출처** | `reference/papers/sota/P4_Continuous_Uplift_PtO_2412.09232.pdf` · arXiv:2412.09232v2 (2025-05-20) · 코드 https://github.com/SimonDeVos/UMCT (p.1) |
| 🏷 **유형** | 학술논문 (preprint, De Vos · Bockel-Rickermann · Lessmann · Verbeke) |
| 🔍 **확인 수준** | 부분 확인 (§1–6 본문 + 부록 A–F 전문을 **텍스트 추출로** 정독; Fig 3–10은 이미지 렌더링 불가(pdftoppm 없음)로 그래프 값 미확인 — 캡션·본문 서술만 확인. 코드 저장소 미확인) |
| 📅 **연도** | 2024 (v1) / 2025 (v2) |
| 🎯 **우선순위** | 🔥필독 — "할인율(연속) × 예산 제약 배분" 파이프라인의 뼈대 |

## ❓ 문제
기존 uplift modeling(UM)은 이진 treatment + "CATE 순위 top-k" 휴리스틱에 머문다.
할인율·용량처럼 **연속 dose**가 되면 (i) 개체별 dose-response(CADR) 추정이 필요하고
(ii) 배분 공간이 커져 greedy 순위로는 최적화가 안 되며 (iii) 예산 외 제약(공정성 등)·
비용민감 목적함수를 넣을 방법이 없다 (§1, §2.3.3). 또한 UM을 "효과 추정"과 동일시하는
문헌의 혼선을 지적하고 UM = **제약 하 배분 최적화**로 재정의 (Definition 1, §2.1).

## 📊 데이터
- IHDP 기반 **semi-synthetic**: 원본 747 관측 × 25 변수 (부록 C). dose와 outcome 모두
  Nie et al.(2021) VCNet 생성식으로 인공 생성 (Eq. 30–33), dose·outcome 모두 [0,1] 정규화.
- 정답 CADR을 알기 때문에 MISE·regret 계산 가능. 실데이터 검증 없음 (§6 저자 인정).
- 분할: 하이퍼파라미터는 내부 5-fold CV, factual MSE 최소 모델 선택 (§5.3.1); 평가는 별도 test set (Fig 9 캡션).
- dose bin δ=10 고정, 교란 수준 고정 (§5.3, 부록 D).

## 🛠 방법
**2단 predict-then-optimize (Fig 2, §4).**
1. **예측**: CADR μ̂(s,x)=E[Ŷ(s)|X=x] 추정 → CADE τ̂_s(x)=μ̂(s,x)−μ̂(0,x) (§3.2).
   추정기 4종 비교: S-Learner(RF), S-Learner(MLP, 디바이어싱 없음), DRNet, VCNet (§4.1).
   식별 가정: Consistency·Ignorability·Overlap(모든 x가 모든 dose에 양의 확률) (Assumption 1–3, 부록 B Eq. 29).
   추정기는 "off-the-shelf"로 취급, 교란 제거는 주 관심사가 아니라고 명시 (§4.1).
2. **최적화**: CADR을 δ개 dose bin으로 이산화 → 개체 i·dose d마다 이진 변수 π_{i,d}를 둔 **ILP** (Eq. 11–18):
   - 목적: max Σ_i V_i = Σ_i Σ_d π_{i,d}·τ̂_{i,d}·b_i (b_i=개체별 benefit; b=1이면 uplift U)
   - 예산: Σ_i Σ_d π_{i,d}·c_{i,d} ≤ B (Eq. 12; 실험에선 cost ∝ dose, §3.3)
   - 개체당 정확히 하나의 dose(0 포함) (Eq. 17), 이진 (Eq. 18)
   - 선택: 그룹 간 평균 dose 비율 ±ε_DT, 평균 기대효과 비율 ±ε_DO (Eq. 13–16)
   - 선형이기만 하면 어떤 제약·목적도 추가 가능 (§2.3.4). Gurobi 11.0 사용 (§5.3).
3. **비교 휴리스틱**: 각 개체의 argmax τ̂ dose를 고른 뒤 그 uplift로 순위 매겨 예산 소진까지 배정 (§5.3.1, multi-treatment 방식).
4. **평가 지표**: V^exp(추정으로 배분·추정으로 평가), V^presc(추정으로 배분·정답으로 평가), V^opt(정답/정답) (Eq. 19–21);
   Regret=V^opt−V^presc (Eq. 23), 정규화 regret (Eq. 24); 예산 B를 0→B_max로 훑는 Value/Uplift curve와 AUVC/AUUC (§5.2).

## ⭐ 핵심 발견
- **예측 정확도(MISE) ≠ 배분 품질(AUUC)**: S-Learner(MLP)가 MISE 최저(0.044)지만 AUUC 2–3위,
  DRNet은 MISE 2위(0.049)지만 AUUC 최하(ILP@140 0.799), MISE 최악인 S-Learner(RF, 0.060)가
  AUUC 최고(ILP@140 0.892, @250 0.951) (Table 3). 원인: 배분에 중요한 고효과 dose 구간에서의 오차가 결정적 —
  DRNet은 s∈[0.9,1.0] 급락 구간을 놓침 (§5.3.1, Fig 9a/9c).
- **ILP ≥ 휴리스틱, 차이는 예산이 빠듯할 때만**: AUUC@140에서 ILP가 RF 0.837→0.892, DRNet 0.649→0.799로 개선;
  VCNet은 동일(0.827) (Table 3). 예산 ≈140 이후 둘은 같은 해로 수렴 (§5.3.1).
- **비단조 CADR → 예산을 다 쓰지 않는 게 최적**: 예산 ≈140에서 uplift 곡선이 평탄화, 더 주면 과처치로 손해 (§5.3.1, Fig 3 서술).
- **목적함수 정렬이 중요**: 비용민감(V) 최적화 정책이 V^presc에서 우위, 특히 저예산에서; 반대로 U 지표에서는 열위 —
  고uplift·저benefit 개체가 빠짐 (§5.3.3, Fig 7).
- **기대효과 기반 제약은 실제에서 보장 안 됨**: 할당 공정성(ε_DT)은 결정론적이라 정확히 통제되지만,
  결과 공정성(ε_DO)은 추정 CADE 기반이라 실제(ground truth)와 괴리 (§5.3.2, Fig 4b). → 결과 기반 제약 전반에 해당.
- **ILP 확장성 한계**: 문제 크기 N 증가 시 ILP 런타임 급증, 휴리스틱은 잘 확장 (부록 F.2, Fig 10; 구체 수치는 그래프 미확인).
  δ를 늘려도 U^presc 이득은 빨리 포화, 계산시간은 계속 증가 (부록 D, Fig 8).

## ▶ 적용
1. **파이프라인 구조 그대로 채택**: (c) CATE/CADR 추정 모듈과 (d) 최적화 모듈을 분리. 대시보드 what-if(예산·재고·마진 슬라이더)는
   **최적화 단계만 재실행**하고 모델은 재학습하지 않는다 (§2.3.2의 모듈성 논거). LLM 에이전트의 "승인된 함수"도 이 2개로 나눈다.
2. **dose 정의(실습)**: 가격할인 행사는 실현 할인율 = 1 − (판매금액/수량)/정상가 를 item×store×week 단위로 계산해 연속 dose로 사용.
   N+1·사은품 등 이산형은 별도 treatment 열로 두고 ILP의 "정확히 하나 선택"(Eq. 17) 집합에 {무행사, 할인 d1..dδ, 1+1, 2+1}을 함께 넣어
   **다중·혼합 treatment 배분**으로 확장 (논문은 다루지 않음 — 우리 확장).
3. **추정기**: 1순위 S-Learner(LightGBM/RF, 할인율을 피처로) — 논문에서 결정 품질 최고 (Table 3).
   단 실습 데이터는 MD 선택 편향이 강하므로 `econml`의 `LinearDML`/`CausalForestDML`에 할인율을 연속 treatment로 넣고
   (`treatment_featurizer`로 스플라인/다항 dose 기저) 교란 보정 버전을 병행, 두 곡선을 겹쳐 그려 차이를 리포트.
4. **진단 플롯 필수**: (a) 세그먼트(카테고리·점포 유형)별 관측 할인율 히스토그램 — Overlap 확인, 관측 없는 dose bin은 ILP 후보에서 제외;
   (b) 세그먼트별 추정 CADR 곡선 + factual 산점 (Fig 9 형식); (c) 예산 0→B_max **Value curve**와 AUVC (§5.2) — 평탄화 지점이 "추가 예산 무의미" 근거.
5. **모델 선택 기준을 MISE/MSE가 아닌 결정 품질로**: 실데이터엔 정답이 없으므로, 실습 POS 공변량 위에 알려진 비단조 할인 반응곡선을
   주입한 semi-synthetic 셋을 만들어 추정기별 정규화 regret (Eq. 24)로 고른다.
6. **목적함수 = 증분 공헌이익**: V_{i,d} = τ̂_{i,d}(증분수량)×단위마진(d) − 할인비용(d) 로 **dose별 benefit b_{i,d}**를 쓴다
   (논문은 개체별 b_i 하나 — 할인율이 마진을 바꾸므로 확장 필요). 정산유형(벤더 분담률)을 비용 c_{i,d}에 반영.
   제약: 예산(Eq. 12), 재고 Σ 예측수량 ≤ 재고, 최소마진율 — 모두 선형이라 그대로 추가 (§2.3.4).
7. **솔버**: Gurobi 라이선스 대신 `PuLP`+HiGHS 또는 OR-Tools CP-SAT. 규모가 크면 item×store를 item×점포군으로 집계하거나
   논문 greedy 휴리스틱을 fallback으로 두고 소규모 샘플에서 ILP 대비 갭을 보고 (부록 F.2 근거).

## ⚠️ 한계
**저자 인정**
- ILP 확장성 제한, 휴리스틱은 부가 제약 불가 (§6, 부록 F.2).
- 비용은 결정론적 가정 — 확률적/불확실 비용 미반영 (§2.3.4, §6).
- 단일 시점 treatment만; 순차 의사결정·시간에 따라 변하는 효과는 미래 과제 (§6).
- 실험이 단일 데이터셋·단일 생성과정 → 일반화 제한 (§6). 다중 treatment·spillover(SUTVA 위반)도 미래 과제 (§2.2, §6).

**내가 본 것**
- **교란 처리 공백**: 추정기를 off-the-shelf로 두고 디바이어싱 없는 S-learner까지 쓰며, 교란 수준도 고정 (§4.1, §5.3).
  "S-Learner(RF)가 최고"는 이 한 설정의 결과일 뿐, MD 선택 편향이 강한 우리 데이터로 일반화 불가.
- **시드 1회 / 분산 미보고**: Table 3에 표준편차·반복 없음 → 추정기 간 AUUC 차이가 노이즈 범위인지 알 수 없음.
- **작은 규모**: N=747(부록 C)에서의 결과. 수만~수십만 item×store 규모에서의 ILP 거동은 미검증.
- **비용 = dose 비례 가정** (§3.3): 할인비용은 실제로 "할인율 × 판매수량"이라 **결과(수량)에 의존** — 논문 틀 밖(response-dependent cost).
  기대수량으로 선형화하면 ILP는 유지되나 추정오차가 비용 제약 위반으로 직결됨 (Fig 4b의 결과 제약 괴리와 같은 구조).
- **시간·간섭 미고려**: 실습 데이터의 행사 전후 수요 이동(pull-forward), 동일 점포 내 대체/잠식(cannibalization)은 SUTVA 위반인데 논문 틀은 이를 무시.
- 실데이터에서는 V^presc·regret을 계산할 수 없어 논문의 평가 지표 대부분이 그대로는 무용 — semi-synthetic 검증 설계가 따로 필요.
- 그래프 수치(Fig 3–10)는 이미지 미확인이므로 본 카드에서 그래프 기반 수치 주장은 하지 않았다.

## 🚫 적용 가능성
**조건부** — **최적화 단계(이산화 CADE → ILP, 예산·재고·최소마진 제약, 비용민감 목적)는 실습·본선 모두 바로 가능**:
고객 ID 없이도 개체를 item×store(×week)로 두면 되고, 필요한 입력은 dose별 증분효과 행렬과 비용·마진뿐이다.
**예측 단계는 조건부**:
- 실습: (i) 행사가 MD 선택(비무작위)이라 Ignorability(Assumption 2)가 약함 → DML/교란 공변량(과거 판매추세, 카테고리, 점포, 계절) 보정과
  시차 시작(staggered) 구조를 이용한 이벤트 스터디로 교차검증해야 함; (ii) 실현 할인율이 몇 개 수준(예: 10/20/30%)에 몰리면
  Overlap(Assumption 3) 위반 → 관측된 dose bin만 후보로 허용; (iii) 18개 유형 중 N+1·사은품 등 이산형은 논문 범위 밖 → 다중 treatment로 직접 확장.
- 본선: 카드 할인율(연속)은 논문 설정과 정확히 일치하고 고객 단위 이력이 있으면 개체=고객/방송슬롯 수준 CADR이 가능.
  사은품(이산)은 같은 ILP의 추가 선택지로 넣는다. RCT 로그가 있으면 Ignorability 문제가 크게 완화되고 regret 근사 평가도 가능;
  없으면 실습과 같은 교란 리스크. 고객 수가 크면 ILP 대신 휴리스틱/집계 필요 (부록 F.2).
