# [D1] Causal Machine Learning for Promotions: Industry Evidence and Applications

| | |
| :--- | :--- |
| 🔗 **출처** | `reference/papers/Causal Machine Learning for Promotions.pdf` · KDD 2025 Workshop (Causal Inference and Machine Learning in Practice), Toronto · DOI는 PDF에 `10.1145/XXXXXXX.XXXXXXX` 자리표시자로만 인쇄됨(실제 DOI 없음), arXiv ID 없음 · 저자 Xu, Hu, Das, Wang (DoorDash) |
| 🏷 **유형** | 학술논문 (업계 워크숍 논문, 6쪽) |
| 🔍 **확인 수준** | 원문 정독 (p.1–6 본문 전체·Table 1–3·Algorithm 1·참고문헌, 텍스트 추출로 읽음. Fig 1–2는 이미지 렌더링 실패로 그림 자체는 못 봤고, Fig 2는 추출된 노드 라벨 "User Context / Re-entry / Promotion / Order"만 확인) |
| 📅 **연도** | 2025 |
| 🎯 **우선순위** | 🔥필독 |

## ❓ 문제
일률적 프로모션(예: 전원 30% 할인)은 증분 주문보다 마진을 더 빨리 깎는다. "신규에게만 쿠폰", "일 예산 상한" 같은 규칙 기반 휴리스틱은 사용자별 프로모션 민감도 차이를 반영하지 못한다 (§1, p.1).
핵심 질문은 두 가지다. (1) 프로모션을 **discrete treatment**(누구에게 줄지)로 볼지 **continuous treatment**(얼마나 깊게 줄지)로 볼지. (2) CATE 추정치를 예산 제약 아래에서 배정 정책으로 어떻게 바꿀지 (§1의 contribution 목록, p.1–2).

## 📊 데이터
- DoorDash 내부 impression 단위 로그. 각 행은 한 사용자가 특정 프로모션에 노출된 기록이다 (§3.1.3).
- **Case 1** (비음식 카테고리 trial 프로모션): 캠페인은 적격 사용자 전원에게 균일하게 나가고, **소규모 randomized holdout**을 control로 둔다 (§3.1.3). 피처는 행동, 주문 이력, vertical engagement, 프로모션 반응이다 (§3.1.3). 오프라인 평가는 k-fold CV로 했고 fold 수는 명시되지 않았다 (§3.1.4).
- **Case 2** (음식 주문 할인 깊이): **1개월 holdout 데이터셋**. control은 무할인, treated는 여러 할인 수준에 노출된 사용자다 (§3.2.2). outcome은 노출 후 주문 여부(binary)다 (§3.2.2).
- 표본 크기, 사용자 수, 기간 분할 방식은 **어디에도 수치로 나오지 않는다.**

## 🛠 방법
1. **Treatment 정식화** (§2.1.1)
   - Discrete/multi-arm: $t\in\{0,1,\dots,K\}$, arm별 CATE $\tau_k(x)=E[Y(k)-Y(0)\mid x]$.
   - Continuous: $\tau(t,x)=\partial_t E[Y\mid T=t,x]$. 그대로는 식별되지 않으므로 $\tau(t,x)=\tau(x)\cdot t$ (t에 대한 선형성)를 가정해 DML이 쓸 수 있게 만든다. 비선형 대안으로 RBF 임베딩(DISCO, arXiv:2406.06433)을 언급한다 (§2.1.1, §3.2.3).
2. **추정기** (§2.1.2): S-learner, T-learner, DML 비교. DML은 $\tilde Y=Y-\mu_y(X)$, $\tilde T=T-\mu_t(X)$로 잔차를 만든 뒤 $\tilde Y$를 $\tilde T$에 회귀한다. 논문은 "non-randomized exposure에 강건하다"고 서술한다 (p.3). Case 1에서는 production ranker를 개조한 Category Transformer도 비교했다 (§3.1.4).
3. **최적화** (§2.2): $\text{Reward}(i,k)=\tau_k(x_i)-\lambda c_k$, $\pi^*(x_i)=\arg\max_k$ ($k=0$ 무프로모션 포함). 제약은 전역 예산 $\sum_i c_{\pi(i)}\le B$, arm별 quota, 적격성(사용자·지역·가맹점 카테고리)이다 (§2.2.2).
4. **Case 1 배정** (Algorithm 1, p.4): uplift를 내림차순으로 정렬하고, validation에서 상위 P% 관측 uplift $G_P$를 최대화하는 $P^*$를 고른다. 상위 $P^*$에는 최고 점수 arm을, 나머지에는 무프로모션을 배정한다.
5. **Case 2 배정** (§3.2.4): 온라인에서는 예산이 실시간으로 변하므로 하드 예산 대신 **비용/보상 비율 제약** $\sum c_i(t)/\sum \text{Reward}(i,t)\le\theta$로 바꾼다. 최적에서는 한계 비용/보상 비율이 같아지므로 $t_i^*=\max\{t\le t_{max}: c_i(t)/\text{Reward}(i,t)\le\theta\}$로 배정한다.

## ⭐ 핵심 발견
- **Discrete vs continuous 판단 기준** (§1, §4): 오퍼가 고정된 형태(무료배송, X% 고정)여서 결정할 것이 "누구에게"뿐이면 discrete로 둔다. 할인 수준이 여러 개이고 결과에 의미 있게 영향을 주면 continuous로 둔다. Case 1에서는 할인 tier별 adoption이 비슷했고 데이터가 희소해서 tier를 **2개 arm(dollar off / no delivery fee)으로 통합**했다 (§3.1.1).
- **오프라인 비교, out-of-sample 기준** (Table 1, §3.1.4): DML이 Qini 8.03%, Uplift@30 1.11%로 1위다. S-learner는 in-sample Qini 31.81%였지만 out-of-sample은 0.49%로 과적합이었다. T-learner는 0.09%, Category Transformer는 out-of-sample Qini 1.18%(in-sample 8.31%)였다. 이 결과로 DML을 production 기본값으로 채택했다.
- **Case 1 온라인 A/B** (Table 2, §3.1.5): 균일 타게팅과 causal 타게팅의 order rate lift는 2.43%와 2.44%로 같았는데, cost index는 100에서 **55**로 떨어졌다. 증분 주문당 비용이 약 절반이 된 셈이다.
- **Case 2 온라인 A/B** (Table 3, §3.2.5): 고정 금액은 lift 2.21%, cost 100이었고, 최적화 금액은 lift **2.56%**, cost **28**이었다. 비용이 70% 넘게 줄었다.
- **보고된 함정들**
  - (a) lifecycle 단계(신규/기존)를 섞어 학습하면 단계 지시변수를 넣어도 out-of-sample uplift가 나빠진다. 동질 cohort로 나눠 학습하는 편이 안정적이다 (§3.1.3).
  - (b) 쿨다운(예: 28일) 뒤 같은 캠페인에 재진입하면 상관된 impression이 생겨 효과가 편향된다. first-exposure / per-entry(+이전 노출 횟수 피처) / sequential 세 가지 중 per-entry를 채택했다 (§3.1.3).
  - (c) 의도한 할인 $\tilde T$와 실제 받은 할인 $T$가 캡·적격성 때문에 다르다(non-compliance). 그래서 **실제 적용된 T를 로깅**해 DML에 넣는다 (§3.2.2).
  - (d) 학습 데이터의 treatment support(예: $2/$4)와 정책의 action space($0.5~$5, 0.5 단위)가 다르다. continuous 모델로 보간한다 (§3.2.2).
  - (e) 선형성 $\tau(x)t$는 깊이별 ATE를 그려 근사 선형인지 확인한 것이 근거다 (§3.2.3).

## ▶ 적용
1. **Treatment 설계 표를 먼저 만든다** (§3.1.1 기준 적용). 실습 데이터의 18개 프로모션 유형별로 판매 lift의 분포를 보고, 차이가 작거나 표본이 희소한 유형은 arm 3~4개로 통합한다. 예: {가격할인, N+1 증정, 콤보 할인/증정, 구독}. 가격할인 안에서는 할인율(정상가 대비 %)을 **continuous T**로 따로 만든다.
2. **추정기는 EconML을 쓴다.** discrete arm에는 `econml.dml.LinearDML(discrete_treatment=True)` → `CausalForestDML(discrete_treatment=True)`, 할인율에는 `LinearDML`(T 연속, $\tau(x)t$ 선형)을 쓴다. 단위는 item×store×week이고, cross-fitting은 **item 단위 GroupKFold**로 해서 같은 상품이 train과 nuisance fold에 걸쳐 누수되지 않게 한다. S-learner(LightGBM에 T를 피처로 넣는 방식)는 baseline으로만 두고 in-sample과 out-of-sample 차이를 반드시 보고한다 (Table 1의 과적합 교훈).
3. **선형성 진단 플롯**: 할인율 구간(0–10, 10–20, 20–30%…)별 binned ATE를 신뢰구간과 함께 그려, 선형 가정을 채택할지 판단한다 (§3.2.3 방식). 꺾이면 구간 dummy를 multi-arm으로 쓰거나 RBF 인코딩을 쓴다.
4. **재진입 대응**: 같은 item이 반복해서 행사에 들어가는 것을 per-entry로 처리한다. "직전 N주 행사 횟수"와 "직전 행사 종료 후 경과 주"를 피처로 넣는다 (§3.1.3). 같은 방식으로 행사 직후 post-promo dip 구간을 outcome window에 포함할지 명시한다.
5. **Cohort 분할 학습**: 신상품(출시 후 N주 이내)과 기존 상품, 카테고리 대분류별로 모델을 따로 학습해 pooled 모델과 out-of-sample 순위 안정성을 비교한다 (§3.1.3).
6. **최적화 층**: 목적함수를 매출 uplift가 아니라 **증분 공헌이익** $\tau_k\cdot\text{margin} - \text{프로모션 비용}(\text{정산유형별 분담 반영})$으로 바꾼다. 대시보드 슬라이더는 $\lambda$ 또는 §3.2.4의 비율 제약 $\theta$로 노출한다. 재고·최소마진은 §2.2.2의 eligibility/quota 제약 자리에 넣는다.
7. **평가 지표**: Qini와 uplift@k는 진짜 대조군이 있어야 의미가 있다. 실습 데이터에서는 DR pseudo-outcome 기반 Qini(`econml`의 `DRTester` 또는 `sklift` + DR 점수)로 대체하고, 행사 시작 전 기간 placebo로 보완한다.

## ⚠️ 한계
**저자 인정**
- 연속 처치 효과는 추가 가정 없이는 식별되지 않아서 선형성을 부과했다 (§2.1.1, §3.2.3).
- 의도한 할인과 실제 할인의 non-compliance가 체계적이면 편향된다 (§3.2.2).
- 타게팅이 역효과를 낼 수 있다(침해적 광고, retention futility) (§3.1.6).
- Case 1은 데이터가 희소해 세분화 모델링을 할 수 없었다 (§3.1.1).
- 후속 과제로 sequential/RL과 adaptive experimentation을 남겼다 (§4).

**내가 본 것**
- **식별이 사실상 RCT holdout에 기대고 있다.** Case 1은 randomized holdout이 control이고 (§3.1.3), Case 2도 holdout 데이터다 (§3.2.2). DML이 non-random 노출에 강건하다는 서술(p.3)은 unconfoundedness(관측 피처로 배정이 설명된다는 가정)를 전제한 것인데, 이 가정을 점검하거나 overlap/propensity 진단을 한 결과는 없다.
- A/B 결과(Table 2, 3)에 **표본 수, 신뢰구간, 유의성이 없다.** Cost index는 상대값이라 절대 비용을 알 수 없다. Table 2의 2.43%와 2.44% "동일 lift"도 오차범위 정보가 없다.
- Table 1은 시드와 분산이 없고 fold 수도 없다. DML의 nuisance 모델, 최종 단계 모델, multi-arm 처리 방식도 명시되지 않아 재현할 수 없다. 코드도 없다.
- 본문에 자기참조 오류("As discussed in Section 3.1.2" — 실제로는 §2.1.2, p.3)와 "calculated offline and applied offline in real time"(§2.2.4) 같은 비문이 있다. 워크숍 수준의 검수다.
- 최적화 식 $\tau(x)t-\lambda c(t)$은 확률 단위의 uplift와 금액을 섞는다. 선형 uplift와 비선형 비용 아래에서 해가 경계($t_{max}$)로 몰릴 수 있는데, 이 문제를 논의하지 않는다.
- 모든 것이 **사용자 단위** 개인화다. 상품, 매장, 방송 슬롯 단위 이질성은 다루지 않는다. 경쟁 상품으로의 cannibalization이나 수요 이전(pull-forward)도 고려하지 않는다.

## 🚫 적용 가능성
**조건부**
- **실습(편의점 POS)**: 고객 ID가 없어서 이 논문의 핵심인 **사용자 단위 CATE와 개인 타게팅은 불가하다.** 대신 단위를 item×store×week으로 바꾸면 상품·매장 특성별 CATE로 옮겨 쓸 수 있다.
  - 더 큰 문제는 식별이다. 논문은 randomized holdout이 있었지만, 실습 데이터의 프로모션은 MD가 고르고 시작 시점도 엇갈린다. 그래서 DML만으로는 선택편향(잘 팔릴 상품을 골라 행사)을 제거한다고 주장할 수 없다.
  - 따라서 staggered DID(예: Callaway–Sant'Anna, `csdid`/`differences`)로 평균 효과를 먼저 식별한다. DML/CausalForestDML은 행사 전 판매 추세와 가격을 통제 변수로 넣은 **이질성 탐색용**으로 쓰고, pre-trend와 placebo가 통과할 때만 결과를 채택한다.
  - Discrete/continuous 구분, tier 통합 기준, 재진입 처리, cohort 분할, 비율 제약 최적화는 그대로 이식할 수 있다.
- **본선(홈쇼핑)**: 고객 이력, 카드 할인율(연속), 사은품 유형(이산)이 주어지면 이 논문 구조와 **거의 1:1로 대응**한다. 사은품은 Case 1처럼 multi-arm으로, 카드 할인율은 Case 2처럼 continuous DML로 다룬다.
  - 다만 RCT/holdout 로그가 없으면 위와 같은 식별 한계가 그대로 남는다. Qini 같은 오프라인 uplift 평가도 진짜 대조군 없이는 근사에 그친다.
  - 실제 카드 할인율이 청구 할인 한도나 카드사 조건 때문에 의도와 다를 수 있으므로, §3.2.2처럼 **실제 적용된 할인율 컬럼**이 있는지 먼저 확인해야 한다.
