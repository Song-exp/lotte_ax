# [C2] Difference-in-Differences with Multiple Time Periods (Callaway & Sant'Anna)

| | |
| :--- | :--- |
| 🔗 **출처** | `reference/papers/sota/C2_Callaway_SantAnna_1803.09015.pdf` · arXiv:1803.09015v4 (2020-12-01 판) · 게재: *Journal of Econometrics* 225(2), 2021 |
| 🏷 **유형** | 학술논문 (계량경제 방법론 + 실증 예시) |
| 🔍 **확인 수준** | 부분 확인 (§1–6 및 Appendix A–B를 pypdf 추출 텍스트로 정독; **Figure 1 그림 미확인**(축 텍스트만 추출됨), 수식은 추출 텍스트에서 재구성, **Supplementary Appendix(not-yet-treated·anticipation 결과, Monte Carlo) 미열람**) |
| 📅 **연도** | 2018 초고 / 2020 v4 / 2021 게재 |
| 🎯 **우선순위** | 🔥필독 |

## ❓ 문제
처리 시점이 단위마다 다르고(staggered adoption) 기간이 여러 개인 DiD에서, 관행인 TWFE
회귀(정적 3.2, 동적 event-study 3.3)는 처리효과가 이질적·동적이면 **음의 가중치**가 붙은
가중평균을 추정해 "모두 양의 효과인데 β가 음수"가 될 수 있다 (§3, p.13–14; Goodman-Bacon,
Sun & Abraham 인용). 또 기존 다기간 DiD는 공변량 조건부 평행추세를 다루지 못했다 (§1, p.3).
저자들은 ① 분해된 인과모수 ATT(g,t) 식별 → ② 목적별 집계 → ③ 추정·추론의 3단계 분리를 제안한다 (§1, p.2).

## 📊 데이터
방법론 논문 + 실증 1건. 미국 최저임금 인상 → 10대 고용, 2001–2007 연간 카운티 패널
(QWI), 연방 최저임금이 $5.15로 고정된 기간. 29개 주 2,284개 카운티 (§5, p.27; Table 2 주석).
그룹 = 최초 인상 연도(2004/2006/2007), 미처리 = 인상 안 한 주. 공변량은 **처리 이전 시점 고정값**
(2000 County Data Book: 인구, 백인비율, 1990 학력, 1997 중위소득·빈곤율, 지역) (§5, p.27).
분할·검증셋 개념 없음 (인과추정).

## 🛠 방법
**표기 (§2.1, p.5–6).** D_t ∈ {0,1}, G = 최초 처리 시점(미처리면 G=∞), G_g = 1{G=g},
C = 1{G=∞} (never-treated). ḡ = 데이터 내 최대 G. 일반화 성향점수
p_{g,s}(X) = P(G_g=1 | X, G_g + (1−D_s)(1−G_g) = 1); p_g(X) = P(G_g=1 | X, G_g + C = 1).

**목표모수 (§2.2, p.7).** ATT(g,t) = E[Y_t(g) − Y_t(0) | G_g = 1] — "g기에 처음 처리된 그룹의
t기 평균처리효과". 그룹·시간·노출기간 e = t−g 에 대한 이질성을 전혀 제한하지 않음.

**가정 (§2.1–2.3, p.5–9).**
- A1 비가역성(Irreversibility): D_1 = 0, D_{t−1}=1 ⇒ D_t=1. 1기에 이미 처리된 단위는 **제거** (각주 3, p.5). 처리가 꺼지는 설정은 범위 밖 (각주 4, p.6).
- A2 랜덤 샘플링(패널 iid); 반복횡단면은 App. B (Assumption B.1, p.40 — 구성 변화 배제).
- A3 제한적 예상(Limited anticipation): 알려진 δ ≥ 0에 대해 t < g−δ 이면 E[Y_t(g)|X,G_g=1] = E[Y_t(0)|X,G_g=1]. δ=0이 **no-anticipation** (p.8). δ를 키우면 평행추세 가정이 처리 전 구간까지 확장되어 **더 강해짐** (Remark 1, p.9–10; 각주 9, p.11).
- A4 조건부 평행추세(never-treated 대조): t ≥ g−δ 에 대해 E[ΔY_t(0)|X,G_g=1] = E[ΔY_t(0)|X,C=1] (p.8).
- A5 조건부 평행추세(not-yet-treated 대조): t ≥ g−δ, t+δ ≤ s < ḡ 에 대해 E[ΔY_t(0)|X,G_g=1] = E[ΔY_t(0)|X,D_s=0,G_g=0] (p.8).
- A6 Overlap: P(G_g=1) > ε **그리고** p_{g,t}(X) < 1−ε (p.9). → 그룹 크기가 양(+)이어야 한다는 것이 최소 그룹크기 조건의 형식적 형태.

**식별 (Theorem 1, p.11; 식 2.2–2.7, p.10).** 기준기간은 g−δ−1 (그룹 g의 Y(0)가 관측되는 가장 최근 기간)로
**long difference** Y_t − Y_{g−δ−1} 사용. 세 가지 동치 estimand:
- OR: E[ G_g/E[G_g] · (Y_t − Y_{g−δ−1} − m_{g,t,δ}(X)) ], m = 대조군의 조건부 결과변화 회귀 (2.3, 2.6)
- IPW: 처리군 가중 G_g/E[G_g] − 대조군 가중 p(X)C/(1−p(X)) 정규화(Hájek) (2.2, 2.5)
- DR: 둘을 결합, 성향점수 **또는** 결과회귀 중 하나만 맞으면 일치 (2.4, 2.7; Remark 5)
- 공변량 무관 시 (2.8): ATT = E[Y_t−Y_{g−1}|G_g=1] − E[Y_t−Y_{g−1}|C=1] — 그룹 g와 대조군만 남긴 2×2 DiD를 (g,t)마다 따로 돌리는 것과 같음 (Remark 3, p.12).
- not-yet-treated 사용 시 대조군은 "t+δ 시점까지 미처리" 단위이고, 모두 결국 처리되면 t < ḡ−δ 까지만, 마지막 그룹은 식별 불가 (p.11).
- 공변량을 TWFE에 선형으로 넣는 것(Remark 4)은 X-동질 효과 + 공변량별 추세 부재가 아니면 ATT(g,t)가 아님 (p.12).
- **공변량은 처리 이전(pre-treatment) 변수만**; 처리 후 공변량 명시적 배제 (Remark 7, p.12–13). 패널 이론에서 X에 시간첨자 없음(시점 불변 취급, §2.1); RC에서는 X 분포가 시점 불변이어야 함 (B.1, p.40).

**집계 (§3, 식 3.1, Table 1 p.15).** θ = Σ_g Σ_t w(g,t)·ATT(g,t), (δ=0, never-treated 존재 가정).
| 모수 | 정의 / 가중치 | 위치 |
| :--- | :--- | :--- |
| θ_es(e) (dynamic/event-study) | Σ_g 1{g+e≤T} P(G=g \| G+e≤T) ATT(g,g+e) | (3.4) |
| θ_es^bal(e; e′) (balanced) | e′기 이상 노출이 관측되는 그룹만: 1{g+e′≤T} P(G=g \| G+e′≤T) ATT(g,g+e) | (3.6) |
| θ_sel(g̃) (group) | 1/(T−g̃+1) Σ_{t≥g̃} ATT(g̃,t) | (3.7) |
| θ_c(t̃) (calendar) | Σ_g 1{t̃≥g} P(G=g \| G≤t̃) ATT(g,t̃) | (3.8) |
| θ_c^cumu(t̃) | Σ_{t≤t̃} θ_c(t) (가중치 합 = t̃−1) | (3.9) |
| θ^O_W ("simple") | 1{t≥g} P(G=g\|G≤T)/κ — 모든 사후 (g,t) 그룹크기 가중 평균 | (3.10) |
| θ^O_sel (권장 overall) | Σ_g θ_sel(g) P(G=g\|G≤T) | (3.11) |
| θ^O_es, θ^O_c, θ^{O,bal}_es(e′) | event-time/calendar 평균 | (3.12–3.13) |

**추정 (§4, p.19–20).** 2단계: (g,t)별로 성향점수(로짓 등)와 결과회귀를 parametric 적합 → DR 표본유사체 (4.1–4.2).
Hájek형이라 가중치 합이 유한표본에서 1 (p.20). overlap 부족 시 OR 권장 또는 trimming(단, 목표모수 변경) (Remark 9, p.21).
이론은 **large n, fixed T** (p.21).

**추론 (§4.1–4.2, p.23–26).** 영향함수(Theorem 2) 기반 **multiplier bootstrap**: 각 반복에서 영향함수에
평균0·분산1 iid 가중치 V(Mammen 2점분포)를 곱함 — 성향점수 재추정 불필요, 부트스트랩 표본에서 그룹이
비는 문제 없음 (p.23–24, 식 4.6, Theorem 3). Algorithm 1: IQR 기반 표준편차 추정 + sup-t 임계값으로
**동시(simultaneous) 신뢰대** (p.24, Corollary 1). **군집**: 관측치별 대신 군집별 V를 뽑으면 됨, 단
군집 수가 "많을" 때만 유효; 적으면 Conley–Taber, Ferman–Pinto 등 (Remark 10, p.25, 각주 16).
집계모수는 가중치 추정오차 ξ^w 를 포함한 영향함수로 추론 (Corollary 2, p.26). 군집 수 조건은 ATT(g,t)보다
집계모수에서 충족되기 쉬움 (Remark 13, p.26). 처리 전 ATT(g,t)는 **short difference** Y_t−Y_{t−1}로 계산해
pre-trend 진단 (Remark 12, p.25).

## ⭐ 핵심 발견
- **TWFE와 정성적으로 다른 결론**: 조건부 PT 하에서 TWFE −0.008(SE 0.006, 비유의) vs simple weighted avg −0.033, θ^O_sel −0.031 (Table 3(b), p.30; §5.1, p.31–32). 무조건부 PT에서는 TWFE −0.037 vs −0.052/−0.039로 비슷 (Table 3(a)).
- **효과가 노출기간에 따라 커짐**: event study e=0..3 = −0.027, −0.071, −0.125, −0.136 (무조건부). 단 e=2,3은 2004 그룹(일리노이 1개 주)만으로 계산됨 — 비균형 event-study의 꼬리는 소수 그룹이 지배 (p.29; Table 3(a)).
- **Balanced event study**(e′=1, 2004·2006 그룹만) e=0,1 = −0.027, −0.071 → 비균형과 동일한 것은 우연·구성상 이유 (각주 17, p.30). 균형화 = 구성변화 제거 대신 효율 손실 trade-off (§3.1.1, p.16–17; 분해식 3.5).
- **never vs not-yet 선택은 가정 선택**: δ=0일 때 A4는 처리 전 추세를 제한하지 않지만 A5는 제한함; never-treated가 크고 비슷하면 A4, 작거나 이질적이면 A5 (p.9; Remark 2). pre-test로 고르지 말 것(Roth 2020) (각주 8, p.9).
- **계산비용 낮음**: 전 (g,t) + 부트스트랩 1000회 3.0초(노트북) (p.31). 구현은 R `did` 패키지 (p.1 각주, §6 p.32).
- 저자 인정 한계: 일부 처리 전 pseudo-ATT 유의 → PT 위반 시사, 처리 강도(인상폭) 이질성 (§5.1, p.32).

## ▶ 적용
초안 설계(item×week, first clean onset, never+not-yet 대조, −4..+end+4, 유형별 비교)에 대해:
1. **유지**: 단위 item×week, 그룹 = clean onset 주차, ATT(g,t) 먼저 → 집계 분리. TWFE 정적/동적 회귀는 비교용 벤치마크로만 (§3, p.13–14).
2. **변경 — 비가역성 위반 처리**: 프로모가 ~30일 후 꺼지고 재점등되므로 A1(p.5) 위반. 대응: (a) 처리를 "onset 이후 경로(intention-to-treat of first onset)"로 재정의하고 사후 창은 **첫 프로모 종료 + 4주에서 절단**, (b) 사후 창 내 **재점등 item은 제외 또는 별도 플래그**, (c) 결과 해석을 "프로모 기간 효과 + 종료 후 이월(pull-forward/dip) 효과"로 명시. 비가역 아닌 on/off 설정 자체는 dCDH 계열(각주 4)로 넘길 것.
3. **변경 — not-yet-treated 정의 강화**: A5 대조군은 "t+δ 시점까지 **실제로 D=0**"이어야 함 (p.8, 2.5). 초안의 not-yet-treated에 **1월 등 dirty 프로모 이력·onset 이전 비-clean 프로모가 있는 item을 넣으면 오염** → 대조 item은 해당 주 ±28일 무프로모 조건을 동일하게 적용. never-treated(≥80% 판매주)는 treated와 판매 안정성 분포가 다르므로 Remark 2대로 never-only / not-yet-only / 둘 다 3개 추정치를 **병렬 보고**.
4. **변경 — 공변량은 onset 이전 고정값만**: 카테고리, 가격대, onset 전 4주 평균판매량·판매주 비율·점포 커버리지 등 **pre-period 요약치**를 X로 (Remark 7). 프로모 중 가격·진열 등 사후 변수 금지. DR 추정(성향점수 로짓 + 결과회귀)을 기본으로, 극단 p̂ 경고 시 OR (Remark 9).
5. **변경 — 집계 선택**: 리포트 headline = θ^O_sel(그룹 평균 후 그룹크기 가중, 3.11); 시뮬레이터용 반응곡선 = **balanced event study θ_es^bal(e; e′)**, e′ = 최소 프로모 길이(예: 4주)로 고정 (3.6). 프로모 길이가 item마다 달라 비균형 θ_es(e)는 e가 커질수록 긴 프로모 item만 남는 구성변화(3.5) → 반드시 균형판과 같이 그림. 월초 시작 85% → 그룹은 사실상 월별 ~11개 cohort이므로 calendar 집계 θ_c(t)로 계절·월초 효과 혼입 점검.
6. **추가 — anticipation**: 체인 공지 프로모는 소비자 사전 인지 가능(구매 이연) → 주 단위 δ=0 기본, δ=1 민감도 (A3, p.8). δ↑는 PT를 강화시킨다는 점 명시 (Remark 1).
7. **추가 — 추론**: item 단위 multiplier bootstrap, 군집 = item(수천 개라 "large" 충족, Remark 10). 같은 프로모 ID가 여러 item에 동시에 걸리므로 **promo-campaign 수준 군집** 민감도도 실행 — 이 경우 군집 수가 적으면 무효 (각주 16). 동시 신뢰대(Algorithm 1)로 event-study 그림.
8. **추가 — 다가처리(gift/price/pay)**: 논문은 이항처리만. 유형별로 **별도 CS 추정**(각 유형의 clean onset 그룹 vs 같은 무처리 풀) 후 비교하되, 유형 간 차이는 처리 item 모집단이 달라 인과적 "유형 효과 차이"가 아님을 명시; 동시발생 0.7% item-day는 제외. 최소 그룹크기: (g, 유형) 셀 item 수가 작으면 A6의 P(G_g=1)>ε 실질 위반 → 셀 ≥ N(예: 30) 미만은 인접 주 병합 또는 제외하고 기록.
9. **구현**: R `did::att_gt(yname, tname, idname, gname, xformla, control_group = "nevertreated"|"notyettreated", anticipation = δ, est_method = "dr", clustervars, bstrap=TRUE, cband=TRUE)` + `aggte(type = "simple"|"group"|"calendar"|"dynamic", balance_e = e′)`. Python: `csdid`(R did 포팅), `differences`(ATTgt), `pyfixest`의 DiD 모듈 — **이 Python 목록과 인자명은 논문 밖 지식**이므로 설치 후 R 결과와 소규모 교차검증 필수.

## ⚠️ 한계
- **저자 인정**: staggered·비가역 처리만 다룸(각주 4, p.6); large-n fixed-T 이론(p.21); 군집 수 적으면 bootstrap 무효(Remark 10); overlap 부족 시 IPW/DR 부정확·trimming은 모수 변경(Remark 9); 실증에서 pre-trend 일부 유의·처리강도 이질성(p.32); 연속/다가 처리 미지원(처리는 이항 D_t).
- **내가 본 것**:
  - 프로모 데이터는 on/off 반복(처리 item 중앙값 123 프로모일/년, 25%는 ≥273일)이라 "clean onset" 표본이 처리 item의 일부로 선택됨 → 추정된 ATT는 **"28일 공백 후 시작된 프로모"에 국한**된 효과, 상시 프로모 item으로 외삽 불가.
  - 주차 T≈52로 큰 T 구간 + (g,t)셀 수백 개 → fixed-T 근사와 동시 신뢰대 폭이 커질 수 있음. 논문 예시는 T=7, 그룹 3개뿐.
  - 체인 전역 프로모(점포 차원 없음)라 점포 간 변이는 이용 불가; 같은 월초에 많은 item이 동시 onset → 대조군(not-yet)이 그 주에 얇아질 수 있음.
  - 최소 그룹크기에 대한 구체적 임계값은 논문에 없음(A6의 ε만) — N 기준은 내 설정.
  - 시점 불변 공변량 요구는 논문에선 "pre-treatment"로만 기술(Remark 7); 패키지가 시간가변 X를 기준기간 값으로 처리하는 방식은 논문 밖 정보라 미확인.
  - 그림(Figure 1) 미확인 — pre-trend 유의 여부는 본문 서술(p.32)에만 의존.

## 🚫 적용 가능성
**조건부** —
- 연습 데이터(편의점 POS, item×week, 비가역 아님): **조건부 가능**. 단위·대조군·공변량·집계 프레임은 그대로 맞지만, A1 비가역성이 깨지므로 "first clean onset + 첫 종료 후 4주 절단 + 재점등 제외"로 처리를 재정의해야만 ATT(g,t) 해석이 성립 (§2.1 A1). 고객 ID 부재는 문제 아님(집계 패널로 충분). 유형 비교는 유형별 개별 추정으로만 (이항처리 한계).
- 본선(홈쇼핑): **방송 슬롯**은 시간 단위 on/off 처리라 staggered 비가역 가정과 불일치 → 이 논문 직접 적용 **불가**, dCDH/이벤트별 stacked DiD 쪽. **카드 할인율(연속)**은 이항 D만 지원하므로 **불가**(연속처리 DiD 확장 필요 — 논문 밖). **고객 단위 데이터**가 오면 "고객의 첫 프로모 노출/첫 카드혜택 사용"을 G로 하는 staggered 설계는 **가능**하나, 노출 선택(self-selection)이 커서 조건부 PT(A4/A5) + DR + overlap 진단이 필수. **사은품 유형**은 유형별 별도 추정이면 가능.
