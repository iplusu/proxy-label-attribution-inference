# eval_PREREG — fixed-partition 봉인 평가 사전등록 (Panel 7 T3, 초안 v5)

- 상태: **초안 v5.** PI N1 A(사후층화 분산)와 N2 A(T4 reps 20,000) 반영. T3 검증 v1(2크루나 G1–G4·[M]·[L], 코루나 F1–F7)과 v2 재검증(코루나 verify2 F1–F5)의 지적을 반영했다.
- 봉인 절차는 §9에 있다. 봉인 전에는 누구도 EVAL seed를 계산할 수 없다(commit-reveal).
- 근거: PLAN §4 T3·T4·T5·T5b, PI 결정 P1 B·P3 A·P6 A, PD v7 L289(정본 `e5_proposal/project_description_v7.tex`).
- 데이터: 합성 데이터만 쓴다. 사람 대상 데이터와 GPU는 쓰지 않는다.
- **서술 수위**: "prespecified simulation with disclosed development runs"로 고정한다.
  - DGP는 고정이고 DEV와 EVAL은 seed만 다르다. 따라서 EVAL은 개발한 시뮬레이션을 새 난수로 재현하는 일이다.
  - PD에서 "confirmatory", "validated"는 쓰지 않는다.
- 범위: 결과는 두 합성 DGP(A, B)를 전제로 한 근거다. 실제 과제 전반의 외부 타당도 근거로 쓰지 않는다. 두 family를 독립 검증 표본 수로 합산하지 않는다.

## 1. H2 게이트 문언 (PD v7 L289 — 글자 그대로)
> For the fixed-partition extension gate require, in each prespecified regime and including policy features, coverage $\ge 0.93$ and wrong-sign rate $\le 0.05$ among declared non-null features, a declaration rate of at least 20\% for those features over all draws with abstentions counted, and an exact-null false-declaration rate of at most 0.05 within Monte Carlo tolerance; near-null features, with $|\theta_j|$ below a prespecified effect size, are included in these rates and also reported as a separate stratum.

- L289 첫 문장의 기초 H2(GLM fresh task, wrong-sign ≤ 0.02)는 이 평가의 범위 밖이며, 여기서 판정하지 않는다.

### 1.1 조작적 정의 (`masks`, `summarize`)
- **목표 θ**: 사용한 partition(fine 또는 merge)의 참값 $\theta_j=\sum_c b_{jc}\mu_c$.
- **마스크**
  - `exact_null` = $|\theta_j|<10^{-12}$
  - `non_null` = ¬exact_null
  - `near_null` = non_null ∧ $|\theta_j|<\delta$, **δ = 0.02**
  - `signal` = non_null ∧ ¬near_null
  - **policy는 효과 크기 층과 별개인 태그다.** 집계는 pooled로 하고, policy 층의 선언·coverage·오부호는 따로 보고한다.
  - near-null은 non-null 주 지표에 포함하고 별도 층으로도 보고한다.
  - null은 두 갈래로 나눈다.
    - `null_orig`: coarse와 fine 목표 모두에서 0
    - `null_struct`: pruning 때문에 0이 된 특징
  - **null 조건은 `null_orig`로 판정한다.** `null_struct`의 선언과 fine 부호 탈락은 따로 보고한다.
- **선언**: 지원 조건을 충족하고(가중치 $b_{jc}\ne0$인 모든 셀에 gold ≥ 5), 비보정 marginal 95% θ 구간이 0을 배제하면 선언한다. 이 선언 집합은 두 구간 종류에 공통이다.
- **구간 두 종류** (같은 선언 집합에 적용)
  - 비보정: z = 1.96
  - **BY-style 보고 구간**: draw마다 선언 수가 R이면 $z=\Phi^{-1}(1-Rq/(2D))$, q = 0.05. Benjamini–Yekutieli 2005(doi:10.1198/016214504000001907)의 형태를 따른다.
    - 이 구간은 coverage만 바꾸고 선언률과 오부호 분자는 바꾸지 않는다.
    - BY의 보장(PRDS, 단측)은 이 설정에서 성립하지 않는다. 추정치가 공유 gold 때문에 상관되고 선택이 양측이기 때문이다. 따라서 결과는 경험적 비교로만 서술한다.
    - 선언했는데 BY 구간이 0을 포함한 건수(`by_contains0`)를 공개한다.
- **coverage / wrong-sign**: 분모는 선언된 non-null 수다. 선언이 0건이면 NA로 두고 게이트는 미달로 본다.
- **declaration rate**: 분모는 non-null 특징 수 × reps이고, 기권과 미지원을 포함한다. non-null 특징이 없으면 NA이고 미달로 본다.
- **exact-null 오선언**: 분자는 선언된 null_orig 수, 분모는 null_orig 특징 수 × reps다.
  - 목표는 0.05이고, 허용폭은 §1.2에서 따로 정한다.
  - null_orig가 없는 regime은 null 조건을 "NA"로 둔다. 이 regime은 null 안전성을 확인한 사례로 세지 않는다.

### 1.2 주 판정 (`primary_gate`)
- **주 팔 = `ours`, 주 구간 = BY-style.** 비보정 구간 결과는 2차로 함께 공개한다.
- **후보 셀 10개**: {A, B} × {fine 800, fine 1,600, merge 400, merge 800, merge 1,600}.
  - 10개가 실제로 존재하고 대응 fine 셀도 존재할 때만 종합 판정한다. 하나라도 누락되면 `missing`과 사유를 기록하고 **전체를 미달로 본다.**
  - **중복 규칙**: merge가 같은 family, 같은 예산의 fine과 partition과 목표 θ가 같으면 `duplicate-of-fine`으로 남긴다. 이 경우 fine 셀을 대표로 판정한다. 두 셀은 난수열이 달라 수치는 다를 수 있으며, 그 사실도 공개한다.
  - 셀마다 상태(counted / duplicate-of-fine / missing), 통과·실패 이유, 그리고 고유 counted 셀의 AND를 기록한다.
- **null 허용폭** (regime 다중성 반영)
  - 독립 단위는 outer replicate다.
  - $\text{cap}=0.05+z_k\sqrt{0.05\cdot0.95/\text{reps}}$, $z_k=\Phi^{-1}(1-0.025/k)$
  - k는 null_orig를 가진 counted regime의 수다. DEV에서는 k = 8, z = 2.734, reps 500일 때 cap = 0.0767이었다.
- 그 밖의 셀(fine n = 100–400, merge n = 100–200)은 기권 영역을 서술하는 용도다. 미달 regime과 값은 그대로 공개한다(PI P6 A).
- **T7 예약 문구** (2크루나 G1): PD에 "H2 coverage is judged with the selection-adjusted reporting interval the method outputs for declared signs." 취지의 문장을 넣는다. 최종 문안은 T7에서 정한다.

## 2. Family (DGP; `FAMILIES`)
- **A** = Panel 6 fixture와 같다.
  - D = 6, $P(x_6=1)=0.08$, policy = x3, 상호작용 x1·x3.
  - `--regress`는 Panel 6 `fixture_results_dc.json`을 5예산 × 2팔에서 정확히 재현한다(dof 보정 없음, DEV seed).
- **B** = 두 번째 저차원 계열이다.
  - D = 5, $P(x_2=1)=0.4$, $P(x_5=1)=0.10$, policy = x2.
  - 계수 lin = [0.8, −0.45, 0.04, 0, −0.9], 상호작용 x1·x3 0.4.
  - proxy 확률: $x_2=+1$이면 $0.45+0.50y$, $x_2=-1$이면 $0.02+0.95y$.
  - **x4는 latent gold DGP에서 비활성이다.** frozen partition마다 x4의 실제 θ와 정책 특징의 θ, θ+ψ를 기록한다. null이나 부호 구조가 설계와 어긋나면 결과로 보고하고, DGP는 다시 조정하지 않는다.
- 두 family는 같은 seed로 각자 독립된 Model 난수열을 시작한다. seed를 공유하는 것은 의도한 설계다.
- d = 20은 이 평가에서 제외한다($2^{20}$ coalition).

## 3. Split
- **fine**: proxy split 8,000건, depth 5, minleaf 60.
- **merge**: 같은 fine 트리에 결정적 nested pruning(`Model.prune`)을 적용한다.
  - 아래에서 위로 올라가며 본다. 직접 자식 중 leaf의 기대 gold 수 $n_{plan}\cdot$(proxy split 질량)이 10 미만이면, 그 노드를 leaf 하나로 접는다. 그 아래의 분할은 모두 사라진다.
  - $n_{plan}$은 해당 예산이다. gold 라벨은 쓰지 않는다.
  - 코드 assert: partition은 모든 점을 정확히 한 번 덮어야 하고, 모든 fine leaf는 유일한 coarse 부모를 가져야 한다. partition map은 결과에 저장한다.
- fine과 merge는 replicate 난수열이 다르다. fine은 매 replicate에서 전 예산을 뽑고, merge는 해당 예산만 뽑는다. 그래서 **fine과 merge의 비교는 비대응 기술 비교**로만 한다.

## 4. 팔과 소표본 처리
- `proxy_only`: pool sandwich, n = 0
- `gold_only`: 셀 평균
- `ppi_marginal`: 같은 power-tuned θ에서 overlap 공분산 항을 뺀 **분산 ablation**이다. 정식 PPI++ 전반의 성능과는 구별한다.
- `ours`: overlap을 포함한 θ·ψ 결과와 선택 규칙
- **분산 추정 (PI N1 A, 2026-12-20)**: 실현된 gold 셀 수와 pool 셀 수에 조건화한 사후층화 분산을 쓴다(Holt & Smith 1979).
  - 셀 c의 표본분산 $s^2_{YY,c}, s^2_{TT,c}, s_{YT,c}$(gold, 분모 $n_c-1$)와 pool 분산 $\tau^2_c$(분모 $N_c-1$)를 쓴다. $n_c\le1$인 셀의 gold 항은 0이다. 이런 특징은 지원 조건(gold ≥ 5)에서 이미 기권한다.
  - $\mathrm{Var}(\hat\theta_j)=\sum_c b_{jc}^2\,[\,s^2_{u,c}/n_c+\lambda_j^2\tau^2_c/N_c+2\lambda_j s_{uT,c}/N_c\,]$, 여기서 $s^2_{u}=s^2_{YY}-2\lambda s_{YT}+\lambda^2 s^2_{TT}$, $s_{uT}=s_{YT}-\lambda s^2_{TT}$이다. ψ·교차공분산·`ppi_marginal`·`gold_only`도 같은 셀 단위 식을 쓴다(코드 `Model.replicate`).
  - 이 식은 기존 기대 셀 수 기반 영향함수 분산과 점근적으로 같다. 따라서 T4가 확인하는 정리(Proposition 2)의 내용은 바뀌지 않는다.
  - 이전의 $n/(n-C_{used})$ 보정은 이 분산으로 대체한다. `--regress`는 Panel 6 재현을 위해 기존 경로(기대 셀 수, 보정 없음)를 유지한다.
  - λ는 기존 식 그대로 둔다. 2크루나 verify2에 따르면 분산 최소 λ 대비 효율 손실은 약 3%이고, 추론 타당성에는 영향이 없다.
  - add-one 셀 분산 하한은 **채택하지 않는다.** DEV에서 미달 regime을 본 뒤 고르는 보정이 되기 때문이다.
  - 진단(`null_decl_with_zero_var_cell`): null_orig 선언 중, 가중치가 있는 지원 셀에 gold 분산 0인 셀이 있었던 건수를 보고한다. DEV reps 500(v4 분산) 기준으로 A-merge n=400은 25/29, B-merge n=400은 18/37, A-merge n=800은 13/33이었다.
- paired 통계는 같은 family × split × budget 안에서 팔끼리만 낸다(공통 draw). 우월성 표현은 쓰지 않는다.

## 5. 해상도 지표 (merge)
- regime마다 다음을 보고한다: $\theta^{fine}$ 대비 $|\theta-\theta^{fine}|$, 부호가 바뀐 특징(0 포함), 셀 수 C, null_struct 목록.
- PD에는 "gold 예산이 식별 가능한 해상도를 정한다"는 방향으로 쓰고, 실측값만 쓴다.

## 6. T4 검사 (`t4_check`; 전용 난수열 seed + 2)
- 대상: `ours`, fine split, n ∈ {800, 1,600}, 두 family, **reps 20,000**(T4 전용, PI N2 A).
  - DEV에서는 이 reps로 n = 800의 희소 셀 특징도 지원 draw 400개 이상을 확보했다(reps 20,000 기준 A x6 8,622, B x5 13,478). EVAL에서도 확보된다는 보장은 없으며, 미달이면 NA로 처리한다.
- 특징별 비교(지원 draw ≥ 400이고 MC 분산 > 0인 경우)
  - θ: $\overline{se^2}$ 대 $\widehat{\mathrm{Var}}(\hat\theta)$
  - ψ: $\overline{pse^2}$ 대 $\widehat{\mathrm{Var}}(\hat\psi)$
  - 교차: 해석적 $\overline{\mathrm{Cov}}(\hat\theta,\hat\psi)$ 대 MC 공분산. 해석식은 $-\hat v_u/n+\lambda(1-\lambda)\hat v_P/N+(1-2\lambda)\hat c_{uv}/N$이다(고정 λ 선형화의 선도항).
- 판정
  - θ와 ψ는 상대오차 |rel| ≤ 0.10. PLAN 기준을 그대로 쓴다.
  - 교차는 `cross_std_cov_error` $=(\text{cov}_{an}-\text{cov}_{MC})/\sqrt{\mathrm{Var}_{MC}(\hat\theta)\mathrm{Var}_{MC}(\hat\psi)}$, 절댓값 ≤ 0.05. 공통 MC 척도로 표준화한 공분산 오차이며, 두 상관계수의 차와 구별한다.
  - MC 상대 SE $\sqrt{2/(n_{sup}-1)}$는 따로 출력한다(reps 20,000에서 약 0.01–0.015). 교차 지표의 MC SE는 θ–ψ 상관(−0.80 ~ −0.94)이 강해 이보다 크다.
  - 사전 지정 검사 수(특징 × 예산 × {θ, ψ, 교차}), 평가 가능 수, 충족 수, NA 사유를 각각 기록한다. NA가 하나라도 있으면 전체 T4는 "미확정"으로 기록하고 통과로 세지 않는다.
- **T4 결과와 PD L242 처리 (봉인 전 고정)**: T4가 통과일 때에만 L242의 "will prove"를 정리문으로 바꾼다. 미달이거나 미확정이면 "will prove"를 유지하고, T4 수치를 MC SE와 함께 보고한다.

## 7. T5b planner (P1 B — 1회 적용; PLAN "개발 task에서 잠근 n을 별도 task에 1회 적용")
- **잠금** (`--mode lock-planner`, DEV seed + 1, reps 200 → `planner_lock.json`, 봉인 입력)
  - target ID: DEV fine 목표에서 $|\theta|\ge\delta$인 특징
  - planner 규칙
    - pilot은 n = 200이다.
    - power 예산 $200(2.80\,se_j/|\hat\theta_j|)^2$와 support 예산 $10/\min$ 셀 질량 중 큰 값을 쓴다. pilot에서 지원되지 않은 특징은 support 예산만 쓴다.
    - replicate마다 특징별 값의 최댓값을 구하고, 그 DEV 중앙값을 {400, 800, 1,600}으로 올림한다. 1,600을 넘으면 None(censored)이다.
  - 비교자: support-only 추천, 고정 1,600
  - uncapped 값과 power 분기 실행률을 함께 기록한다.
- **적용** (EVAL seed + 1, 별도 planner-EVAL 과제). PLAN의 "별도 task"는 **같은 family의 새 draw**로 해석한다. split 표본을 새로 뽑으므로 fine 트리도 새로 만들어진다. 잠긴 target의 apply 시점 θ를 기록하고, |θ| < δ이거나 0이어도 그대로 채점한다.
  - 잠근 n마다, target을 올바른 부호로 선언한 비율의 평균을 구한다.
  - **H3 결정 endpoint**: planner n에서 이 평균이 0.80 이상이면 통과다. censored면 실패다.
- **2차 지표** (2크루나 G4 A, 코루나 verify2 F4)
  - power 분기 실행률(DEV)
  - replicate별 최소 충분 grid n의 분포(해결률 ≥ 0.8이 되는 최소 n)와 `none_sufficient_in_grid`
  - 추천 검열 여부, 비교 가능 replicate 수
  - 과다·과소 추천률: 검열되지 않은 추천과 관측된 최소 충분 n이 모두 있는 replicate로만 계산한다.
  - primary의 추천 검열은 계속 실패로 본다.
- **공시**
  - DEV에서는 pilot target이 200/200 모두 미지원이었다. 그래서 power 분기는 한 번도 실행되지 않았고(실행률 0), 추천은 support 규칙만으로 1,600이 나왔다(A 963.9, B 1,039.0 → 1,600).
  - planner와 support-only의 추천 n이 같으면 "saturation"으로 공개한다. power 항의 추가 효용은 둘이 다를 때만 해석한다.
  - PD 문구는 "budget recommendation driven by the support rule"로 한정한다.
  - PD L290의 sampling-width factor 1.5 조항은 이 평가로 검증하지 않는다(미검증으로 표기).
- 희소 셀이 없는 Family C를 추가하는 안(2크루나 G4 B)은 새 설계라 PI가 결정할 사항이다. 이번 봉인에는 넣지 않는다.

## 8. SST-2 smoke 팔 (D6 C, 게이트 없음)
- 동결 출력만 쓴다: `e6_v3/pilot/data/labels_P2.jsonl`, `sst2_items.csv`, `pilot.py`의 `ppi()`·`text()`. LLM은 호출하지 않는다.
- n ∈ {100, 400, 1,600}에서 각각 gold draw 50회.
- 보고 항목: PPI++와 gold-only의 부호 선언 수, 기준 attribution 대비 오부호율, 구간 폭 중앙값.
- 스크립트 `sst2_smoke.py`의 sha는 MANIFEST에 넣는다. 실행 인터프리터는 `/usr/bin/python3`(pandas·scipy·sklearn 포함, 버전은 MANIFEST env.smoke)로 고정한다. 배선 확인(`--check`, n = 100 draw 1회, 결과 저장 없음)만 봉인 전에 실행했다. 이 결과를 "새 성능 실측"으로 부르지 않는다.

## 9. DEV 이력·seed·개봉 절차
- **DEV seed = 20261219.** Panel 6에서 이미 열어 본 seed다.
- **DEV 개발 이력 (공시)**
  1. 회귀 확인
  2. family B 계수 1회 수정. 초안에는 exact-null이 없었고 정책 반전이 약했다.
  3. prune 규칙 1회 수정. sibling leaf 쌍만 합치는 규칙으로는 희소 셀이 합쳐지지 않았다.
  4. **주 구간을 BY-style로 정할 때 두 구간의 DEV 결과를 이미 볼 수 있었다.** DEV 200 reps에서 BY-style은 9/10, 비보정은 6/10이 통과했다(2크루나 G1). R2에서 코루나는 FCR 제외(P3 B)를 제안했고, PI는 P3 A(FCR 포함)를 승인했다.
  5. 검증 v1 이후 null_orig 분리, replicate 단위 Bonferroni 허용폭, 같은 목표의 중복 처리를 확정했다. DEV v1(200 reps)의 B-merge n=400은 19/200 = 0.095였고, DEV v2(500 reps)에서는 36/500 = 0.072였다. 두 기록 사이에 replicate 수와 마스크·판정 구조가 함께 바뀌었다.
     - DEV v2는 후보 10개 가운데 같은 partition 2개를 제외한 8/8이 통과했다.
     - 같은 v2 저장값, 같은 8셀, 같은 null_orig 분모에 z = 1.96만 적용한 사후 기술 대조에서는 cap이 0.0691이다. 이 cap에서는 A-merge n=800(0.074)과 B-merge n=400(0.072)이 미달이다. 확정 후보의 cap 0.0767에서는 두 셀 모두 통과한다.
     - 판정을 바꾼 규칙은 $z_k$ 하나다. 중복 규칙(k 10 → 8)과 null_orig 분리는 상한과 율을 더 엄격하게 하는 방향이다(2크루나 verify2 §1a).
     - 2크루나는 v1에서 "z_k를 적용해도 B-merge n=400은 여전히 실패한다"고 예측했다. 이 예측은 200 reps 값(SE ≈ 0.015)에 근거했고, 500 reps에서는 맞지 않았다. z_k의 근거는 사전 논리(10개 regime 동시 검정의 FWER 0.224)다.
     - 이 내용은 개발 수치와 규칙 민감도의 공시다. EVAL seed에 두 규칙을 번갈아 적용해 고르는 절차는 없다.
  5-1. 검증 v1 이후 바뀐 설계: planner를 lock/apply 구조로 바꾸고 검열은 실패로 처리했다(DEV planner 포화를 본 뒤의 변경). T4는 reps 5,000에 ψ·교차까지 넣는 구조로 바꿨다. 둘 다 판정을 유리하게 바꾸는 방향이 아니다.
  6. DEV T4(reps 5,000, 기존 분산)에서 희소 셀 특징(A x6, B x5)은 해석 분산을 MC 분산보다 7–12% 작게 냈고, 교차 표준화 공분산 오차는 0.09–0.11이었다. 이 때문에 A는 32/36, B는 26/30만 통과했다. 이 결과를 본 뒤에도 T4 기준은 바꾸지 않았다.
  7. **분산 추정량 변경 (N1, DEV를 본 뒤의 결정).** 2크루나가 6의 원인을 기대 셀 수 기반 분산의 유한표본 편향으로 진단했다($E[1/n_c]>1/E[n_c]$). 사후층화 분산을 DEV seed로 프로브했고, 세 검증자 모두 A를 권했으며, PI가 A를 승인했다. 판정 기준(T4 문턱, H2 게이트)은 바꾸지 않았다. 같은 DEV seed에서 구·신 결과는 아래와 같다.
     - T4: 구 A 32/36 / B 26/30 → 신 A 35/36 / B 30/30. 신 A의 남은 1건은 n = 800 x6 교차 0.0504 > 0.05로 **미달**이다. 따라서 DEV 기준으로도 T4는 통과가 아니다.
     - H2 게이트: 구 8/8 → 신 8/8. null 율은 A-fine-800 0.054→0.056, A-fine-1600 0.056→0.050, A-merge-400 0.066→0.058, A-merge-800 0.074→0.066, B-fine-800 0.020→0.014, B-fine-1600 0.052→0.052, B-merge-400 0.072→0.074, B-merge-800 0.042→0.038.
     - planner_lock: 바이트 동일(support 규칙만 실행).
     - 구 결과 파일은 `dev_results_v2_expectedvar.json`으로 보존하고 MANIFEST에 넣는다. 신 결과는 2크루나 프로브 `probe_ext-claude-2/t3v2/dev_cond.json`과 판정 수치가 일치한다.
  8. **T4 reps 변경 (N2, DEV를 본 뒤의 결정).** 2크루나 verify4에 따르면 reps 5,000에서는 교차 지표의 MC SE가 0.018–0.029다. 이 경우 분산식이 정확해도 A·B 전체 통과 확률은 약 0.56이다(정규 근사, 독립 가정). 그래서 T4 reps를 20,000으로 올렸고, 문턱(θ·ψ |rel| ≤ 0.10, 교차 ≤ 0.05)은 그대로 두었다. PI가 N2 A를 승인했다.
     - 같은 DEV seed에서 T4는 구(5,000) A 35/36 / B 30/30에서 신(20,000) A 36/36 / B 30/30이 됐다.
     - 구에서 미달했던 A x6 n=800 교차는 0.0504에서 0.0348로 바뀌었다. 같은 특징의 θ는 −0.028, ψ는 −0.037이다. 셋 다 같은 방향이라 작은 잔여 과소추정이 있을 수 있으며, 이를 공시한다.
     - B의 최대값은 θ −0.023, 교차 0.019다.
     - H2 부분(regimes, primary_gate)은 구 결과와 바이트 단위로 같다. T4는 별도 난수열을 쓰기 때문이다.
     - 구 결과 파일은 `dev_results_v4_t4r5000.json`으로 보존하고 MANIFEST에 넣는다.
     - reps를 늘리면 실제 편향이 있을 때 이를 검출할 확률도 높아진다. 참 교차오차가 0.05면 미달 확률은 약 0.5다.
- **미달 예상 공유**: EVAL에서 실패할 가능성이 높은 지점은 두 곳이다. B-merge n=400의 null(DEV 0.074 대 cap 0.0767)과 T4 A x6 n=800이다. 후자는 DEV(20,000)에서 교차 0.035 대 문턱 0.05였고, 세 지표가 같은 방향으로 치우쳐 있다. 이 사실을 봉인 전에 PI와 루나에게 알린다(P6 A 경로).
- **봉인** (`--mode manifest` → MANIFEST.json)
  - 필수 항목
    - 실행 조건: `python -O`로 실행하지 않는다. 봉인 검사가 assert로 되어 있어서 `-O`에서는 꺼지므로, harness는 `-O`를 감지하면 실행 전에 종료한다.
    - 봉인 파일: PREREG, harness, smoke, planner_lock, dev_results, dev_results_v2_expectedvar(구 분산 DEV), dev_results_v4_t4r5000(T4 5,000 DEV)의 sha
    - 외부 입력: legacy reference, smoke가 읽는 `pilot.py`, `label_sst2.py`, `mpaa/src/__init__.py`, `mpaa/src/explainers/__init__.py`, `robust_proxy.py`, `sst2_items.csv`, `labels_P1/P2/P3.jsonl`, 기준 train parquet의 sha
    - 환경: Python·NumPy 버전, smoke 인터프리터의 Python·NumPy·pandas·SciPy·scikit-learn·pyarrow(Parquet 엔진) 버전. 인터프리터 경로는 기록만 하고 대조하지 않는다.
    - 고정 config: reps, family, split, budget, δ, merge 기대 gold, T4 reps, 후보 셀, 주 팔·구간
  - MANIFEST sha(digest)를 스레드에 게시한다.
- **seed (commit-reveal)**: digest가 게시된 뒤 2크루나와 코루나가 각자 **sha256(nonce)를 먼저 게시**한다(commit). 둘 다 게시된 뒤 nonce를 공개하고(reveal), 각 nonce가 commit과 맞는지 확인한다. seed = int(sha256(digest + nonce_2크루나 + nonce_코루나)[:8], 16)으로 정하고 SEED.json에 commit 두 개와 함께 기록한다.
- **실행 계약**
  - `eval`과 `replay`는 `--manifest-digest <게시 digest>`와 공개 commit 두 개(`--commit-ext-claude-2`, `--commit-ext-codex`)를 독립 입력으로 받는다. SEED.json의 commit이 게시 commit과 같은지, 각 nonce의 sha256이 commit과 같은지 확인한다.
  - MANIFEST를 현재 파일·외부 입력·환경·config로 다시 계산해 대조한다. SEED.json의 digest 결합과 seed 유도도 확인한다.
  - 하나라도 어긋나면 실행 전에 종료한다.
- **개봉**
  - `--regress --out <scratch>`로 회귀를 확인한다.
  - `--mode eval --manifest-digest <digest> --commit-ext-claude-2 <commit_2크루나> --commit-ext-codex <commit_코루나> --out eval_results.json`을 1회 실행한다.
    - reps는 500으로 고정하고, 출력 경로도 고정한다.
    - 결과는 임시 파일에 완성한 뒤 no-clobber 링크로 한 번만 게시한다.
    - 런 메타데이터(mode)는 `<out>.run.json`에 따로 쓴다.
  - 검증자는 같은 인자로 `--mode replay --out <다른 경로>`를 실행해 독립 재실행한다. 과학 결과 파일을 바이트 단위로 대조한다(`.run.json` 제외). replay는 H2·T4·planner의 과학 JSON만 다시 만든다. SST-2 smoke는 별도 보조 결과이며 replay에 포함되지 않는다.
  - 결과는 미달까지 그대로 공개한다. 평가 결과를 보고 seed나 기준을 다시 정하지 않는다.
