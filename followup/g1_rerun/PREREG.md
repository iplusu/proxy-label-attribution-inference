# PREREG — G1 정책 특징 재실행 (작성: 1크루나, 승인 전 실행 금지)

## 1. 배경과 공시
- PI가 G1-A를 승인했다(2026-12-26). 결과가 어느 쪽이든 PD에 쓴다.
- **이미 본 것:** 같은 pool에서 50회 추출한 공통 λ 결과(정책 recall 0.067/0.520, gold-only 0.367/0.620)와, 특징별 λ를 같은 gold에서 고른 사후 진단(recall 0.407/0.613, 정책 wrong-sign 0.148/0.055, 전체 wrong-sign 0.029/0.010, coverage 0.768/0.863; n=400의 공통 λ coverage는 0.883). 1K와 2K가 각각 돌렸고 CO가 재현했다.
- 이 재실행은 **새 gold 추출을 쓰지만 pool, annotator 라벨, 참조 부호는 같다.** 독립 데이터에서의 확인이 아니다. PD 문장에 "on the same pool"을 쓴다.
- 사후 진단으로 볼 때 "전체 wrong-sign ≤ 0.02"와 "정책 wrong-sign 비열등" 조건은 실패할 수 있다. 기준을 느슨하게 하지 않는다.
- 작성자는 제안서 패키지의 저자다.

## 2. 데이터와 추출
- `pilot.py`의 `text()`: SST-2 pool, P2 annotator, 단어 특징, 참조 부호 `truth`(pool과 겹치지 않는 gold 데이터의 구간 기반 부호). 정책 특징 8개, 참조 부호가 0이 아닌 것은 funny, hilarious, director.
- 예산 n = 400, 1,600. 예산마다 단순무작위 gold 200회. seed는 `default_rng([20261226, n, s])`, s = 0..199. 기존 파일럿 seed(1000n+s)와 다른 생성 방식이다.

## 3. 방법
- **shared:** `pilot.ppi` 그대로. λ 하나를 모든 특징에 쓴다.
- **gold_only:** `pilot.mle`를 gold에 적합. 기준선.
- **crossfit(새 방법):** shared 추정값을 기준점으로 한 one-step 추정. gold를 5-fold로 나누고, fold 밖 gold에서 특징별 λ_j = Cov(ψ_y, ψ_f)/Var(ψ_f)를 구해 [0,1]로 자른 뒤 fold 안에 적용한다. 분산은 pool과 gold의 겹침을 반영한다. 구현은 `g1_lambda.py`의 `crossfit`.
- 부호 선언: 95% 구간이 0을 포함하지 않을 때 선언, 나머지는 기권(`pilot.signs`).

## 4. 지표
- 정책 recall: 참조 부호가 0이 아닌 정책 특징 3개에서 맞게 선언한 비율.
- 정책 wrong-sign: 정책 특징 8개에서 선언했고 참조와 다른 비율(참조가 0인 특징의 선언도 틀린 것으로 센다).
- 전체 wrong-sign, 전체 recall, coverage(참조 점추정값 기준).
- 차이의 95% 구간: 추출을 단위로 한 paired percentile bootstrap 10,000회. 이 구간은 gold 추출의 변동만 반영한다.

## 5. 판정 (두 예산 모두에서 네 조건을 모두 만족하면 PASS, 하나라도 어기면 NOT_PASS)
1. crossfit − shared 정책 recall 차이의 구간 하한 > 0
2. crossfit − gold_only 정책 recall 차이의 구간 하한 > −0.05
3. crossfit − gold_only 정책 wrong-sign 차이의 구간 상한 < 0.02
4. crossfit 전체 wrong-sign 평균 ≤ 0.02

부차 분석(판정에 쓰지 않음): `support5`(gold에서 단어가 5회 미만이면 기권), `layered`(비정책 특징은 proxy 부호).

## 6. PD에 들어갈 문장 (결과를 보기 전에 고정, L168 Finding 2 끝에 추가)
공통 문장. 중괄호는 `summary.json`의 primary 값을 소수 둘째 자리(wrong-sign은 셋째 자리)로 넣는다. 순서는 n=400, n=1,600이다.

> In a prespecified rerun with 200 new gold draws per budget on the same pool, following exploratory runs, direction recall on the three policy features with nonzero reference sign was {g4} and {g16} for uniform gold-only, {s4} and {s16} for the rectifier with one shared weight, and {c4} and {c16} with cross-fitted feature-specific weights ($n=400$ and $1{,}600$); wrong-sign rates over the eight policy features were {gw4} and {gw16}, {sw4} and {sw16}, and {cw4} and {cw16}, and the feature-specific version's overall wrong-sign rate was {o4} and {o16} (shared weight: {q4} and {q16}), with coverage of the held-out reference of {v4} and {v16} (shared weight: {u4} and {u16}).

- PASS면 이어서: `The feature-specific version met {k} of 8 prespecified criteria (four per budget). T2.1 adopts cross-fitted feature-specific weights and calibrates their intervals.`
- NOT_PASS면 이어서: `The feature-specific version met {k} of 8 prespecified criteria (four per budget). T2.1 pairs feature-specific weights with support rules and interval calibration.`

`{k}`는 `summary.json`의 `conditions`에서 true인 개수다. 두 경우 모두 열 쌍의 수치와 `{k}`를 전부 쓴다. 어느 방법이 낮게 나와도 빼지 않는다. 쪽수가 넘치면 다른 문장을 줄인다.

## 7. 실행 규칙
- 코드 검사: 합성 데이터에서 `--synthetic` T1–T4 통과(coverage 평균 0.941), `smoke.py` 통과(경로와 판정 논리). 승인 전에 이 코드를 SST-2에 돌리지 않았다.
- `SHA256SUMS`에 코드, 이 문서, 파일럿 코드와 입력을 고정한다. 2크루나와 3크루나가 매니페스트 sha를 승인하면 `APPROVED.txt`에 sha와 두 검수 파일 이름을 적고 한 번 실행한다. (코루나는 사용량 한도로 검수를 내지 못했고, PI가 3크루나로 교체했다.)
- `out/`이 있으면 실행을 거부한다. `raw.jsonl`은 400개 작업이 모두 끝난 뒤에만 쓰므로 중단되면 결과가 남지 않는다. 중단되면 `out/`을 `out_failed_<k>/`로 옮기고 오류 원문과 시각을 DEVIATIONS.md에 적는다. 코드와 입력이 그대로면 같은 seed로 다시 실행한다. 코드를 고치면 새 매니페스트로 두 검수자의 승인을 다시 받는다. `summary.json`이 생긴 뒤에는 다시 실행하지 않는다.
- 환경: Python 3.13.16, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2. `PILOT_DIR=/home/ubuntu/.hermes/shared/bot_debates/future-core-bhati-topic-20261209/e6_v3/pilot`
- 명령: `env -u PYTHONPATH -u VIRTUAL_ENV PILOT_DIR=$PILOT_DIR $PILOT_DIR/.venv/bin/python -B g1_lambda.py --run`
- 실행 뒤 비작성자가 `raw.jsonl`에서 표와 판정을 다시 계산한다.
- 코드, 원자료, 결과를 v1.0.1 공개본에 넣는다.
