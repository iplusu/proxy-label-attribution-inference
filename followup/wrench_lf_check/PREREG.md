# PREREG — W1 다른 사람이 만든 라벨링 함수가 attribution 부호를 뒤집는가 (작성: 1크루나, 승인 전 실행 금지)

## 1. 배경과 공시
- PI가 2A를 승인했다(2026-12-26). 결과가 어느 쪽이든 PD에 쓴다.
- 묻는 것: SST-2 파일럿의 뒤집힘은 우리가 직접 쓴 지침에서만 나왔다. 다른 연구자가 배포한 라벨링 함수(LF)에서도 gold 라벨과 반대 부호가 나오는가.
- **이미 본 것:** 라벨을 읽지 않는 구조 정보(항목 수, LF가 붙은 pool 크기, 특징 단어 목록, `structure.txt`)와 각 과제의 `readme.txt`. gold 라벨에 적합한 결과, LF 정확도, attribution은 보지 않았다. 내려받을 때 gold 라벨에 결측이 없는지만 셌다.
- 과제는 구조만 보고 골랐다. 작성자는 LF 단어 가운데 cheap, kind, quiet처럼 뒤집힐 만한 단어가 있다고 짐작했다. 그래서 통과를 기대하는 편향이 있을 수 있다.
- 작성자는 제안서 패키지의 저자다.

## 2. 자료
- WRENCH 공식 배포본(HuggingFace `jieyuz2/WRENCH`, 커밋 `d1185f6cfba8d5ace2a39229799cb3f1c136bf66`)의 train 분할. 원문은 재배포하지 않는다.
- 후보: gold 라벨이 train 전체에 있고 LF 내용이 공개된 영어 이진 텍스트 과제 네 개.
- **주 과제:** IMDb, Yelp. train이 1만 건을 넘어 특징 100개 이상에서 구간이 좁기 때문이다. **부차 과제:** YouTube, SMS. 판정에 쓰지 않고 결과는 모두 보고한다.
- 라벨러 라벨: 기권하지 않은 LF의 다수결. LF가 하나도 붙지 않거나 동률인 항목은 뺀다. gold 모델도 같은 항목으로 학습한다. 선택이 텍스트에만 의존하므로 두 모델의 pool은 같다.

## 3. 특징과 모델
- 특징: 단어 출현 여부(소문자 영문 토큰). 배포본 텍스트에 글자 그대로 남은 `\n`(Yelp 항목의 49%)은 공백으로 바꾼 뒤 나눈다.
  - 정책 특징: 공개된 LF 안의 한 단어 키워드. 어간형(`convenien`), 여러 단어 구, IMDb `expression_nexttime`의 `again`(불용어)과 앞말(will, would, ll, d)은 뺀다. Yelp와 YouTube의 TextBlob LF는 감성 사전을 쓰므로 정책 밖 특징에도 직접 영향을 줄 수 있다. 정책/정책 밖 구분은 키워드 기준이다.
  - 정책 밖 특징: 출현 문서 수가 많은 순서로 최대 100개. sklearn 불용어, 3자 미만, LF 키워드를 부분 문자열로 품은 단어는 뺀다.
  - 최소 출현: 주 과제 100건, 부차 과제 20건.
- 모델: 파일럿과 같은 로지스틱 회귀(ridge 1e-3), sandwich 표준오차. attribution은 계수 × E|x−μ|이고 부호는 계수 부호와 같다. 구간은 ridge 벌점이 있는 계수에 대한 것이다. 드문 단어의 계수는 0 쪽으로 줄어, 합성 라벨 검사에서 벌점 없는 참계수에 대한 95% 구간의 coverage는 0.60–0.88이었고 거짓 뒤집힘은 0개였다. 두 라벨에 같은 벌점을 쓴다.
- LF는 부분 문자열로 단어를 찾고 특징은 온전한 토큰이다. 이 차이도 라벨러의 실제 동작이므로 그대로 둔다.

## 4. 지표
- **뒤집힘:** gold 구간과 LF 구간이 모두 0을 포함하지 않고 부호가 반대인 특징. 구간은 과제 안에서 특징 수 × 2(라벨 두 종류)로 Bonferroni 보정한 95%다.
- **잡음 기준:** pool을 반으로 나눠 gold 대 gold로 같은 비교를 200회 했을 때 뒤집힘 수의 95분위수.
- **안정성:** 항목 bootstrap 200회 가운데 95% 이상에서 두 점추정 부호가 반대다.
- 부차: 보정 없는 95% 뒤집힘 수, 선언 상태가 바뀐 특징 수(정책/정책 밖), LF 정확도, 특징별 추정값 전체.

## 5. 판정
과제 통과 = 뒤집힘 수 > 잡음 기준의 95분위수 **그리고** 안정적인 뒤집힘 ≥ 1개. 주 과제 둘 가운데 하나 이상이 통과하면 PASS, 아니면 NOT_PASS.

## 6. PD에 들어갈 문장 (결과를 보기 전에 고정, L135 Finding 1의 "T1 extends these controlled rules…" 앞)
값은 `summary.json`에서 옮긴다. 순서는 IMDb, Yelp다. {w}는 통과한 과제에서 안정적인 뒤집힘 가운데 두 attribution의 |추정값/표준오차| 중 작은 쪽이 가장 큰 단어다.
- PASS: `In a prespecified check with labeling functions written by others (WRENCH IMDb and Yelp, majority vote), {r1} of {d1} and {r2} of {d2} word attributions reversed sign against gold labels on the same items (Bonferroni-adjusted intervals); {p1} and {p2} of these words are keywords in those functions. One example is \emph{{w}}.`
- NOT_PASS: `In a prespecified check with labeling functions written by others (WRENCH IMDb and Yelp, majority vote), {r1} of {d1} and {r2} of {d2} word attributions reversed sign against gold labels on the same items (Bonferroni-adjusted intervals); {p1} and {p2} of these words are keywords in those functions. The result fell short of the prespecified reversal criterion; in the pilot, reversals arose where a guideline rule opposed the gold-label association.`
- {p1}, {p2}는 `reversals_policy`다. {r1}과 {r2}가 모두 0이면 {p} 절을 뺀다. 축약형에서 잘린 조각(don, didn, doesn, isn, wasn 등)은 {w}로 쓰지 않고 다음 단어를 쓴다. 남는 단어가 없으면 예시 문장을 뺀다.
- 두 경우 모두 부차 과제의 결과와 특징별 표는 공개 아티팩트에 넣는다. 통과한 과제가 하나뿐이어도 두 과제의 수를 모두 쓴다. 쪽수가 넘치면 다른 문장을 줄인다.
- 뒤집힘은 "같은 단어 집합을 조건으로 한 로지스틱 계수"에 관한 말이다. LF가 틀렸다는 뜻이나 실제 현장의 빈도로 일반화하지 않는다.

## 7. 실행 규칙
- 코드 검사: `--selftest` 통과(무작위 뒤집기에서 뒤집힘 0, 심어 둔 규칙 하나만 검출, 95% 구간 coverage 0.943).
- `SHA256SUMS`에 이 문서, 코드, 자료를 고정한다. 2크루나와 3크루나가 매니페스트 sha를 승인하면 `APPROVED.txt` 첫 단어로 그 sha를 적고 `--run`을 한 번 실행한다.
- `out/`이 있으면 실행이 거부된다. 중단되면 `out/`을 `out_failed_<k>/`로 옮기고 DEVIATIONS.md에 오류 원문과 시각을 적은 뒤 같은 코드로 다시 실행한다. 코드를 고치면 새 매니페스트로 다시 승인을 받는다. `summary.json`이 생긴 뒤에는 다시 실행하지 않는다.
- 실행 뒤 비작성자가 결과를 다시 계산한다.
- 명령: `env -u PYTHONPATH -u VIRTUAL_ENV <pilot>/.venv/bin/python -B w1_wrench.py --run`, `<pilot>`=`/home/ubuntu/.hermes/shared/bot_debates/future-core-bhati-topic-20261209/e6_v3/pilot`
