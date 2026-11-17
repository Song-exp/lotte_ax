# [P1] FunnelCausalNet: Funnel-aware Joint Conversion-Revenue Uplift for Multi-tier Coupon Allocation

| | |
| :--- | :--- |
| 🔗 **출처** | `reference/papers/sota/P1_FunnelCausalNet_2608.11675.pdf` · arXiv:2608.11675v1 (CIKM 2026 투고본, AMap Alibaba) |
| 🏷 **유형** | 학술논문 (방법론 + 산업 RCT 실증) |
| 🔍 **확인 수준** | 부분 확인 (본문 §1–7 + App. A 전문, Table 1–11 전문 확인. 단 PDF 렌더링 불가로 텍스트 추출본으로 읽음. Fig 1–3 이미지는 보지 못했고 캡션·축 텍스트만 확인) |
| 📅 **연도** | 2026 |
| 🎯 **우선순위** | 🔥필독 (깔때기 분해·예산 할당·ΔROI 정의가 (c)(d) 단계에 바로 연결됨) |

## ❓ 문제
쿠폰 캠페인의 GMV는 `전환(0/1) × 전환 시 주문금액` 구조여서 0이 많고(zero-inflated) 꼬리가 두껍다(heavy-tailed).
기존 방식이 놓치는 점은 세 가지다 (§1).
(i) GMV를 제약 없는 연속값으로 바로 회귀하면 0 질량 때문에 HTE 추정 분산이 커진다.
(ii) 전환 uplift로 매긴 순위와 GMV uplift로 매긴 순위가 어긋나서, 예산이 빡빡하면 증분 GMV를 놓친다.
(iii) 쿠폰이 여러 단계(tier)로 나뉘고 단계마다 전환 탄력성과 객단가 탄력성이 다르다. 그래서 "누구에게 어느 단계를 줄 것인가"는 이진 처치 모형으로 풀 수 없다.

## 📊 데이터
- **Criteo-MT7** (semi-synthetic): N=10K train/eval, 8 tier + control, oracle ITE 제공. baseline 전환율 ≈8%, 할인율 0–14% (Table 2, §5.1).
- **Hillstrom**: 약 64K, 단일 send-vs-control RCT. 범위 밖(scope boundary) 사례를 보여주려고 넣었다 (Table 2, §5.2).
- **OTA Hotel-Coupon** (비공개 산업 multi-arm RCT): 약 4.98×10⁶ exposure records, 약 2.79×10⁶ users. seed마다 50K로 학습하고 약 4.93M으로 hold-out 평가한다 (§5.8, Table 2).
- 분할: record 단위 permutation split 3회. 같은 사용자가 train과 hold-out 양쪽에 들어갈 수 있다고 저자가 인정한다 (§6).
- 변수: 사용자 특성 X, 이산 처치 T∈{0..K}, 전환 Y_c, GMV Y_g ≥ 0 (§3).

## 🛠 방법
1. **깔때기 분해 추정기** (§4.1, Eq. 5–6): 각 arm t마다 `μ_gmv(t)(x) = μ_conv(t)(x) · μ_val(t)(x)`로 놓는다.
   - conversion head: BCE로 학습한다.
   - value head: 전환자만 대상으로 log(1+GMV)에 MSE를 걸고, 예측 때 LogNormal 평균 보정으로 금액 단위로 되돌린다.
   - 손실: `L = L_conv + αL_val + βL_consist + γL_mono`. hard product를 쓰는 방식과 soft penalty를 쓰는 변형이 있다.
   - CATE는 `τ_g,t(x) = μ_gmv(t)(x) − μ_gmv(0)(x)`이다.
2. **분산 근거** (§4.2): 먼저 `Var(Y_g) = pσ_v² + p(1−p)μ_v²`로 분해한다 (Prop 1: 전환자 내부 분산 + Bernoulli 전환 여부 분산).
   - 전환 head가 parametric rate로 수렴하고 두 head의 공분산이 통제된다는 이상적 가정을 둔다.
   - 그 가정 아래 `MSE_funnel / MSE_direct = 1 / (1 + (1−p)μ_v²/σ_v²)`이다 (Prop 2, Eq. 8). 0이 많을수록 이득이 커진다.
   - 계량경제학의 hurdle/two-part 모형(Cragg 1971)과 같은 구조다. 저자도 이를 '보장'이 아닌 regime heuristic으로 규정한다.
3. **불확실성 표시(audit) 층** (§4.3): conversion CATE와 GMV CATE 각각에 split-conformal(CQR류)을 α/2 수준으로 붙인다. 두 구간을 Bonferroni로 묶으면 둘이 동시에 맞을 확률이 1−α 이상이다.
   - 이 구간은 할당기 입력이 아니고 감사(audit)·모니터링용이다.
   - Top-K 경계에서 두 목적의 순위가 어긋나는 사용자를 표시하는 conflict screen도 둔다.
4. **예산 제약 multi-tier 할당** (§3 Eq. 4, §4.4):
   - 제약은 `Σ c(x_i, π(x_i)) ≤ B`이다. 스칼라 승수 λ에 대한 Lagrangian 쌍대 갱신으로 사용자별 문제가 분리된다. 중간 규모에서는 LP relaxation을 기준으로 쓴다.
   - **Anchoring**: 할당 전에, held-in slice의 RCT arm별 평균과 예측 평균의 차이만큼 예측 GMV를 더해 수준 편향을 보정한다.
   - **ΔROI** `= Σ τ̂_g / Σ ĉ`. cost는 할인율 d_k × μ̂_gmv(k)(x)이다 (§5.5).
5. **평가 (EOM)** (§5.8): dual 승수를 바꿔가며 LP KKT 추천을 만든다. 실제 무작위 배정이 추천과 일치한 사용자만 골라 Hájek IPW로 ΔGMV%와 ΔROI를 추정하고, 이를 이어 frontier를 그린다. **이 평가는 RCT 로그가 있어야 성립한다.**

## ⭐ 핵심 발견
- **이득의 핵심은 hard funnel composition 자체다.** direct GMV 회귀(A) 대비 PEHE_GMV가 N=10K에서 25.94→20.26, 100K에서 25.80→15.97로 줄었다. direct 회귀는 funnel 위반(전환 0인데 GMV>0)이 ≥60%였다 (Table 4, §5.3).
- 0 비율을 바꿔가며 본 stress test에서 funnel의 이득은 18–48%였고, p̂≈24%일 때 +48.3%로 가장 컸다. 전환이 매우 드문 p̂=4.6%에서는 +18.1%로 줄었다 (Table 5). 원인은 value head의 표본 부족이다.
- **Soft penalty(B)와 ZILN 우도(D)는 hard 대비 이득이 거의 없다.** ZILN은 N=10K에서 오히려 나빴다 (38.02 vs 20.26, Table 4).
- **추정 정확도와 할당 성과는 별개다.** MT7에서 AUUC_GMV 1위는 EFIN(0.615)이고 FunnelCausalNet은 0.613이다. ATE 오차는 Causal Forest가 4.62로 가장 작았다 (Table 3). 반면 산업 RCT에서는 FunnelCausalNet이 7개 anchor 모두에서 ΔROI 평균 1위였다 (Table 11). 다만 paired-bootstrap CI가 0을 포함하므로 통계적 유의성은 없다 (Table 11 캡션).
- 단일 처치 RCT(Hillstrom)에서는 RERUM(0.747)과 DualHead(0.739)가 이기고 funnel 계열은 진다 (§5.2). 깔때기 분해는 다단계 처치이고 전환이 충분할 때만 이득이 있다.
- **LCB(conformal 하한) 기반 할당은 모두 control로 무너진다** (§5.5). 0이 많아 하한이 지나치게 비관적이 되기 때문이다. 실제 joint coverage는 명목보다 3–15pp 과대였다 (Table 8). 그래서 저자는 할당기에 점추정+anchoring을 넣고 구간은 감사용으로만 쓰라고 권한다 (§4.3).
- Lagrange 할당은 N=10⁶, K=8에서 0.127s였다. 반면 LP는 N=50K에서 11.26s가 걸렸고 500K부터는 실행에 실패했다 (OOM/fail, Table 10).
- 예산 B/B_free=0.05에서 anchored-Lagrangian의 ΔROI는 3.92로 random(3.07)보다 높았다. 다만 anchoring과 allocator를 같이 바꿨기 때문에 둘의 기여는 분리되지 않는다 (Table 7, §5.5).
- 손익분기는 ΔROI = 1/γ(수수료율)이다. γ∈[0.2, 0.3]이면 ΔROI 3.3–5.0이 기준선이 된다 (§5.8). 우리 문제로 옮기면 "ΔROI > 1/공헌이익률"이 손익분기 조건이다.

## ▶ 적용
아래 1–5는 **연습 데이터(편의점 POS, 고객 ID 없음, 비무작위)** 기준이다.
1. **Hurdle 분해를 집계 단위로 옮긴다.** 단위는 item×store×day이고 0 판매가 많다.
   - `매출 = 1[판매>0] × E[매출 | 판매>0]`로 나눈다.
   - 영수증을 (store, POS, timestamp)로 근사하면 더 쪼갤 수 있다: `영수증 수 × 해당 item 포함 비율 × 영수증당 수량 × 단가`. N+1 행사의 효과가 구매 건수에서 오는지, 건당 수량에서 오는지를 이 분해로 가를 수 있다.
   - Table 5를 따라 쓸지 말지 미리 판단한다. item×store×day의 판매 발생률 p̂을 먼저 히스토그램으로 그린다. p̂<5% 구간은 표본 부족으로 이득이 작으니(Table 5) item×store×week로 집계 단위를 올린다.
2. **식별은 논문 방식 대신 관측자료용 추정기로 바꾼다.**
   - 두 head(판매 여부, 판매 시 매출) 각각을 outcome 모델로 학습한다. 추정기는 `econml.dml.CausalForestDML` 또는 `LinearDML`이고, 처치는 18개 promo type을 묶은 이산 다중 처치다.
   - 공변량: 직전 4주 판매, 가격, 요일, 휴일, 점포 특성.
   - 합성은 arm별 `μ̂_conv(t)·μ̂_val(t)` 차이로 한다. τ_val 단독은 전환이라는 처치 후 사건으로 표본을 고른 것이라 인과효과가 아니다. 보고할 때 τ_val 단독을 '효과'로 부르지 않는다.
3. **Anchoring은 RCT arm 평균 대신 staggered DID의 ATT로 한다.**
   - `differences` 패키지 또는 R `did`(Callaway–Sant'Anna)로 promo type별 group-time ATT를 구한다.
   - item×store CATE의 평균이 이 ATT와 같아지도록 additive shift를 건다. 이것이 §4.4 anchoring을 그대로 대체한다.
   - 보정 전후의 예측 증분매출 합계를 같이 기록한다.
4. **(d) 최적화기에는 Lagrangian 할당을 그대로 쓴다.**
   - 결정 변수: (item, promo type) 배정. 비용 c = 할인액 × (1 − 협력사 분담률) + 사은품 원가이고, settlement type 컬럼으로 계산한다.
   - λ를 이분 탐색하는 쌍대 갱신은 numpy로 충분하다. 검증은 소규모 문제에서 `scipy.optimize.linprog`나 OR-Tools LP 결과와 비교한다.
   - 목표는 ΔGMV 대신 **증분 공헌이익**으로 하고, 최소 마진·재고는 추가 제약으로 넣는다.
   - 대시보드에 예산별 (Δ매출%, ΔROI) frontier를 그리고 손익분기선(1/공헌이익률)을 함께 표시한다 (§5.8 형식).
5. **Conformal 구간은 감사용 표시로만 쓴다.**
   - `mapie`로 conversion/value 각각에 α=0.10–0.20 구간을 만든다 (§4.3 권고).
   - 시계열이라 교환가능성이 깨지므로 calibration fold는 **시간 순서상 뒤 구간**으로 자른다.
   - LCB로 할당하지 않는다 (§5.5에서 모두 control로 붕괴).
   - Top-K 경계에서 매출 uplift 순위와 판매여부 uplift 순위가 어긋나는 item을 플래그해서 대시보드 '검토 필요' 목록으로 보낸다.
6. **본선 데이터가 고객 단위 + 무작위(또는 A/B) 로그면** 논문 구조를 거의 그대로 쓴다.
   - 사은품 유형(이산)은 multi-arm으로 다룬다.
   - **카드할인율(연속)은 이 논문이 다루지 않는다** (§3, §6). 할인율 구간을 tier로 이산화하거나 `econml`의 연속 처치 DML로 별도 처리한다.
   - RCT가 없으면 EOM 평가는 쓸 수 없다. 방송 회차 단위 시간 홀드아웃 backtest로 대체한다.

## ⚠️ 한계
**저자 인정**
- 모든 인과 해석은 RCT를 전제로 한다. 관측 로그에서의 식별은 주장하지 않는다 (§3, §6).
- Prop 2는 이상적 가정에 기댄다. shared neural head는 A5(공분산 통제)를 보장하지 않는다 (§4.2).
- 산업 결과는 비공개 데이터 1건이고, permutation split 3회와 서로 상관된 anchor 위에 서 있다. bootstrap CI가 0을 포함한다 (Table 11, §6).
- record 단위 분할이라 사용자 누수가 생긴다 (§6).
- ΔROI는 subsidy-cost 대리지표이고 실제 정산 이익이 아니다 (§5.8).
- 연속 할인 강도(dose)는 다루지 않는다 (§6).
- 공개 코드가 없다 (§5.9).

**내가 본 것**
- ATE 정확도(Table 3)에서 FunnelCausalNet은 21.67로 하위권이다. **수준 보정이 약해서 anchoring이 필수**인데, anchoring 단독의 기여는 ablation으로 분리되지 않았다 (Table 7 설명).
- E2 이득(Table 4–5)은 전부 semi-synthetic이다. 생성기 자체가 hurdle 구조라 funnel에 유리할 수 있다. 저자는 p̂를 바꿔가며 반박하지만 생성 구조 자체는 바꾸지 않았다.
- MT7은 3 seed, 25 epoch이고 baseline은 재구현이다. EFIN과의 차이 0.002는 noise 범위다.
- conformal 구간을 CATE 대상으로 검증했다고 하지만, MT7에서 τ 구간 coverage가 1.000이고 폭이 ~10⁴ 통화단위다 (Table 9). 사실상 정보가 거의 없는 구간이다.

## 🚫 적용 가능성
**조건부**

연습 데이터(편의점 POS)에서 바로 옮길 수 있는 것 (조건: 식별은 이 논문이 아니라 DID/DML이 맡는다):
- **hurdle 분해**: 개인 전환 대신 item×store×day의 판매 발생을 쓰면 집계 데이터에서도 성립한다 (§4.1–4.2).
- **ΔROI·손익분기 정의**와 **Lagrangian 예산 할당기** (§4.4, §5.8). 고객 ID나 무작위화가 필요 없다.
- **anchoring 아이디어**: RCT arm 평균 대신 DID ATT를 기준값으로 쓰는 식으로 바꿔서 쓴다.

연습 데이터에서는 쓸 수 없는 것:
- **논문의 식별 가정 A1(RCT)**: 행사는 MD가 고르고 시작일이 품목마다 엇갈려서 성립하지 않는다.
- **RCT 기반 EOM 평가** (§5.8): 무작위 배정 로그가 필요하다.
- **개인 단위 conversion head**: 고객 ID가 없다.
- **conformal 구간의 유효성 보장**: 교환가능성이 깨진다.

본선(홈쇼핑):
- 고객 이력과 RCT/A·B 로그가 있으면 전체 스택이 거의 그대로 적용된다.
- 카드할인율이 연속값이면 tier로 이산화하거나 별도 연속 처치 추정기가 필요하다 (§6이 미지원 명시).
- RCT 로그가 없으면 연습 데이터와 같은 조건부 판정이다.
