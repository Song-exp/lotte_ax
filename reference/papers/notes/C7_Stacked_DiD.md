# [C7] Stacked Difference-in-Differences (Wing, Freedman & Hollingsworth, 2024)

| | |
| :--- | :--- |
| 🔗 **출처** | `reference/papers/sota/C7_Stacked_DiD_Wing2024.pdf` · NBER WP 32054 (Jan 2024) · 코드: https://github.com/hollina/stacked-did-weights |
| 🏷 **유형** | 학술논문 (NBER working paper, 미심사 — p.1) |
| 🔍 **확인 수준** | 부분 확인 (pypdf 텍스트 추출로 §1–7·App. A 전문, Table 1–5·A1–A2 확인. **Figure 1·2는 이미지 미확인** — 축 라벨/본문 설명만 봄. 수식은 추출 텍스트에서 재구성, 기호 깨짐 있음) |
| 📅 **연도** | 2024 |
| 🎯 **우선순위** | 🔥필독 |

## ❓ 문제
Staggered adoption에서 TWFE는 late-vs-early 비교가 섞여 heterogeneous effect 하에서 잘 정의된 causal effect를 식별하지 못함 (§1, p.3).
대안으로 쓰이던 stacked DID(Cengiz et al. 2019 등)는 "clean control로 sub-experiment를 만들어 세로로 쌓고 회귀" 하지만,
(1) 그 회귀가 **어떤 estimand를 추정하는지** 아무도 유도하지 않았고, (2) event time마다 포함 cohort 구성이 바뀌는 **compositional change** 문제를 다루지 않았다 (§1 p.3–4, §3 Fig.1 설명 p.9–10).

## 📊 데이터
- 응용: ACA Medicaid 확대 → 19–60세 무보험률. ACS 2011–2021, state×year로 collapse. pre=3, post=2, 4개 sub-experiment(2014/15/16/19), 2020·2021은 trim, stacked N=600 (§6, Table 3–4, p.26–28).
- Monte Carlo: Medicare GV PUF, 2,724 county × 15년(2007–2021) 패널을 sampling frame으로, 18% 무작위 처치·3 cohort(2011/13/15), 효과 = 상수 + $20×경과년, pre=post=2, 5,000회, G∈{50…2500} (§5.4, Table 2, p.20–22).
- App. A: CDC Wonder 영아사망률 50주 1978–2020에 상수 효과 주입(진짜 ATT = −4.9), window −6..+10 (p.A1).

## 🛠 방법
**1. 설정·가정** (§2, p.4–5): 처치는 **absorbing**("treatment remains in place until the end of the study period", p.4). 가정 = No Anticipation + Common Trends(비교군 As > a+e, never+not-yet 포함).

**2. Inclusion criteria / trimming** (§3, p.10–11) — event window (κ_pre, κ_post) 고정:
- IC1 (event window): `Tmin + pre + 1 ≤ a ≤ Tmax − post − 1` 인 adoption a만 남김.
- IC2 (clean controls 존재): `Σ_s 1(As > a + post) ≥ 1`.
- Ω = IC1·IC2 모두 만족하는 adoption 집합. 이 안에서는 모든 e∈{−pre..post}, e≠−1에 대해 ATT(a,a+e) 식별 → event time마다 구성이 같음(compositional balance).
- Clean control 대안 정의 (p.11, App. A p.A1): never-treated만 / not-yet만 / **strict: As > a + post + pre** (control이 자기 pre-period에도 있지 않도록).

**3. Target: trimmed aggregate ATT** (식 2, §4 p.12):
θ_e = Σ_{a∈Ω} ATT(a, a+e) · N^D_a / N^D_Ω — cohort의 treated 수 비중으로 가중한 convex combination, 가중치가 e에 대해 불변.
post 요약 = post 기간 θ_e 단순평균 (p.12). 대안 가중(Table 1, p.13): population-weighted, sample-share-weighted(N^D_a+N^C_a).

**4. Stack 구성** (§5.1, p.14–15): D^a_s = 1(As=a), C^a_s = 1(As > a+post), M^a_t = 1(a−pre−1 ≤ t ≤ a+post); I^a_st = M^a_t(D^a_s + C^a_s). 각 a마다 subset → e = t−a로 재색인 → 수직 concat. 관측치 = (unit, sub-exp, event time). 같은 control 행이 여러 sub-exp에 중복 등장.

**5. 왜 naive stacked 회귀가 편향인가** (§5.2, p.15–16): 비가중 stacked DID = θ_e + Σ_j ΔY(0)|treated·(N^D_j/N^D) − Σ_j ΔY(0)|control·(N^C_j/N^C).
treated 추세는 N^D_j/N^D로, control 추세는 N^C_j/N^C로 **서로 다르게** 가중 → sub-exp 내부에서 common trend가 성립해도 추세가 상쇄되지 않음. cohort별 treated share가 다를 때 발생.

**6. Corrective weight** (§5.3, p.17):
Q_sa = 1 (D_sa=1);  Q_sa = (N^D_a / N^D_Ω) / (N^C_a / N^C_Ω) (D_sa=0).
→ control 쪽 sub-exp j 가중이 N^D_j/N^D로 맞춰져 추세 상쇄, DID_ws,e = θ_e.

**7. 회귀식** (식 3, p.18; WLS with Q):
Y_sae = α0 + α1·D_sa + Σ_{h=−pre..post, h≠−1} [λ_h·1(e=h) + δ_h·D_sa·1(e=h)] + U → δ_e = θ_e.
post 평균은 δ의 선형결합(lincom/marginaleffects, fn 7) 또는 재모수화(post 지표 하나 + pre 지표들, p.19) — 둘 다 같은 점추정·SE. 단 단순 treat×post(pre 평균을 baseline) 회귀는 **다른 값**이 나옴 (p.19).
Stacked FE식(식 4: unit×subexp + subexp×event time FE)은 비가중이면 편향, Q 가중하면 FE가 불필요해지며 식 3과 동일 (§5.5, p.23–26; Table 5 col 2=col 4).

**8. Inference** (§5.4, p.20–22): unit(group) 클러스터 권장(sub-exp 간 중복·재사용 의존성 허용). unit×sub-exp 클러스터도 MC에서 거의 동일. wild/block bootstrap 등 표준 대안 가능 (p.23).

## ⭐ 핵심 발견
- 비가중 stacked event study는 **가짜 pre-trend**를 만든다: ACA에서 pre 계수 −1.38, −1.11 (유의) vs 가중 −0.102, −0.303 (비유의); post 평균 −3.97 vs 가중 −2.19 (Table 5 col 1–2, p.29).
- 가중 stacked 계수 = sub-exp별 계수를 treated share로 수작업 가중합한 값과 정확히 일치 (Table 4 col 5, p.28).
- 비가중 FE식은 ACA에선 우연히 근접(−2.22 vs −2.19)했지만 일반적으로는 아님: 영아사망 예시에서 비가중 FE −4.0 vs 가중 −4.7 (진짜 −4.9) (Table 5 col 3–4; Table A1, p.A3). 비가중 FE는 cohort 간 treated share가 일정할 때만 convex (p.25–26).
- 클러스터 수 ≥100이면 두 클러스터링 모두 rejection ≈ .05; G=50에서 .06–.08 (Table 2, p.21–22).
- Clean control 정의(전체 not-yet / strict / never-only)를 바꿔도 가중 추정치 −4.7로 동일, 비가중은 −4.0~−4.1로 모두 편향 → 가중이 정의 선택보다 중요 (Table A2, p.A4).

## ▶ 적용
- **Event 정의를 absorbing에서 on/off로 번역**: 논문은 첫 처치만 다룸(p.4). 우리는 sub-experiment a = (promo 유형, 시작월)로 두고, treated unit = 그 달 onset이고 **[a−pre, a+post] 동안 다른 promo 없음**인 item. 같은 item의 여러 onset은 서로 다른 sub-exp에 각각 treated로 들어갈 수 있다(p.20: 한 unit이 여러 sub-exp에 등장 허용). 기존 4,091 onset(28일 no-promo pre) 필터를 이 규칙으로 재사용.
- **Clean control = "window 전체 무프로모"**: As > a+post를 "[a−pre, a+post+α] 동안 promo 노출 0인 item"으로 교체. strict 버전(α=pre, p.A1)과 never-treated-only를 민감도 분석으로 같이 돌려 Table A2처럼 비교.
- **post 창을 고정**: 기간 가변(+end+4)은 compositional balance를 깨므로 금지. 중앙 기간 30일 → post = 0..4주 + 종료 후 +4주를 넘지 않도록 duration 버킷(예: ~4주 promo만)으로 나눠 각각 stack, IC1으로 2025-02 이전·11월 이후 시작 cohort trim.
- **Q_sa 가중 WLS + item 클러스터**: 유형별로 식 3을 돌려 δ_e 경로 비교. 유형 간 비교는 한 stack에 D×type 상호작용 또는 유형별 stack 각각 → θ_post 차이를 item-cluster bootstrap으로 검정. treated item 수천 개라 클러스터 수 문제 없음(Table 2 기준).
- 구현은 직접 pandas로 (stack + Q 계산 몇 줄) 하고, 검증으로 "sub-exp별 계수의 N^D 가중합 = stacked 계수"를 assert (Table 4 col 5 논리).

## ⚠️ 한계
- 저자 인정: 처치가 absorbing이라는 설정(§2 p.4) — 재처치·on/off 처치는 다루지 않음. Clean control 정의는 설계 선택이며 정답 없음 (p.11). NBER WP, 미심사 (p.1). 효율성(분산) 비교나 공변량 조정은 미전개 — matching control은 "원칙상 가능"으로만 언급 (p.4).
- 내가 본 것:
  - **반복 프로모 = 핵심 리스크.** item이 직전 promo 종료 후 4주 만에 다시 들어오면 pre-window가 이전 promo의 post-promo dip(stockpiling 반동)에 오염 → no-anticipation/common trend 위반. 논문 프레임은 이 carryover를 전혀 다루지 않음.
  - **SUTVA/카니발리제이션**: chain-wide promo라 같은 카테고리의 clean control item이 대체재 수요 이동으로 영향받을 수 있음. 논문 예시(state 정책)엔 없는 문제.
  - Cohort가 사실상 월 단위 ~10개뿐 + 같은 달 onset 다수 → 달력 shock(명절·날씨)이 cohort와 완전 공선. 같은 sub-exp 내 control이 이를 흡수하긴 하나, cohort 수 적음 ≠ cluster 수 적음임을 혼동 말 것.
  - ATT 가중이 treated 수 비중이라 onset이 몰린 달(예: 특정 월 대량 행사)이 θ를 지배. 유형 비교 시 유형별 월 분포가 다르면 θ 차이에 시즌 차가 섞임 → sample-share/균등 가중(Table 1) 민감도 필요.
  - 수식은 텍스트 추출본에서 재구성했으므로 구현 전 원문 PDF p.17 식을 육안 확인할 것.

## 🚫 적용 가능성
**조건부** — 가중치·stack 구성은 sample size만 필요해 우리 POS(item×week, 454점 집계)에 바로 계산 가능하고, item 클러스터 수도 충분(Table 2). 단 논문은 absorbing·단일 처치를 전제(p.4)하므로 (1) onset별 sub-exp + window 내 무프로모 clean control로 재정의, (2) 직전 promo 종료 후 최소 gap(≥ pre + carryover) 조건, (3) post 창 고정(duration 버킷) 세 가지를 지켜야만 θ_e 해석이 성립. 본선 홈쇼핑(방송 슬롯·고객 단위)으로 가면 "처치 = 방송"이 짧고 반복적이라 같은 조건이 더 엄격해지며, 고객 단위면 unit=customer로 같은 틀을 쓸 수 있으나 노출 정의가 선결 과제.
