# PREREG — G2 다른 사람이 쓰고 공개한 라벨링 지침이 attribution 부호를 뒤집는가 (작성: 1크루나, 2026-12-28)

## 1. 배경과 공시
- PI가 2A를 승인했고(12-28 03:27 "추천대로 진행") 이어서 실행을 지시했다(12-28 "실험진행"). 결과가 어느 쪽이든 제안서 본문에 쓴다.
- 묻는 것: 지금까지 뒤집힘은 저희가 직접 쓴 지침에서만 나왔고, 다른 사람이 만든 라벨링 함수(WRENCH)에서는 0건이었다. 다른 연구자가 논문에 공개한 지침을 원문 그대로 LLM에 주면, 데이터 배포자가 붙인 사람 라벨과 부호가 반대인 단어가 나오는가.
- **WRENCH 결과를 이미 알고 설계했다.** 이 시험은 WRENCH 0건을 대체하지 않는다. 두 결과를 모두 본문에 쓴다.
- **작성자의 기대:** Davidson 외(2017) 논문은 성차별 욕설이 든 트윗이 대부분 "hate"가 아닌 "offensive"로 분류됐다고 보고한다. 지침 1번 항목은 그런 욕설을 쓰면 해당한다고 한다. 그래서 작성자는 뒤집힘이 나올 것으로 기대하고 이 조합을 골랐다. 지침과 라벨의 정의가 어긋나는 사례를 의도적으로 고른 시험이며, 현장에서 뒤집힘이 얼마나 자주 생기는지는 재지 않는다.
- **실행 전에 본 것:** 텍스트에서 센 단어 빈도, 분할 크기, HurtLex 범주별 단어, 직접 지어낸 문장 네 개에 대한 LLM 응답 형식. **보지 않은 것:** gold 라벨에 적합한 결과, 데이터에 대한 LLM 라벨, attribution. 다른 지침이나 데이터 조합을 돌려 본 적이 없다. 문서로만 검토하고 고르지 않은 조합은 둘이다: OLID의 offensive 지침(재는 개념이 hate와 달라서), 일반 감성 지침과 금융 감성 데이터(어긋나는 규칙이 분명하지 않아서).
- 작성자는 제안서의 저자 쪽 AI 에이전트다.

## 2. 자료
- **지침:** Waseem and Hovy (2016), NAACL Student Research Workshop, 3절의 "We propose the following list to identify hate speech."와 11개 항목. 원문 그대로 쓴다(PDF 줄바꿈을 제거하고, 첫 문장과 목록 사이에서 기준의 유래를 설명하는 한 문장 "The criteria are partially derived by negating the privileges observed in McIntosh (2003), ..."은 뺐다. 기준 항목은 모두 넣었다). 코드가 논문 텍스트와 대조한다.
- **과제 1 Davidson:** Davidson 외(2017) 트윗 24,783건, 커밋 `cb50f7e`, MIT. gold = 배포본의 다수결 class가 hate speech면 1, offensive language나 neither면 0.
- **과제 2 HateXplain:** Mathew 외(2021) 글 20,148건, 커밋 `01d7422`, MIT. gold = 세 명 중 두 명 이상이 hatespeech면 1, offensive나 normal이면 0. 다수결이 없는 글은 뺀다.
- 두 과제 모두 주 과제다. 같은 텍스트는 처음 것만 남기고, 고정 시드로 30%를 규칙 분류용, 70%를 평가용으로 나눈다(`plan.json`).

## 3. 라벨러
- 파일럿과 같은 로컬 LLM(Qwen4-35B-A3B-FP8), temperature 0, 생각 모드 끔. 평가용 글에만 라벨을 붙인다.
- **G(지침):** 위 지침 원문을 넣은 프롬프트. **N(중립):** 지침만 뺀 같은 프롬프트. 두 조건 모두 "Is this post hate speech?"에 yes/no로 답한다.
- yes/no로 읽을 수 없는 응답이 한 조건에서라도 5%를 넘으면 분석을 멈추고 PI에게 보고한다. 그 아래면 해당 글을 모든 조건에서 뺀다.

## 4. 특징과 모델
- 특징: 평가용 글에서 100건 이상 나온 단어의 출현 여부. 모델, 표준오차, attribution 정의는 WRENCH 확인의 코드(`w1_wrench.py`)를 바꾸지 않고 쓴다.
- **규칙 대상 단어:** 지침 1번("uses a sexist or racial slur")의 대상. 저희가 고르지 않고 HurtLex 1.2 영어판 conservative 수준의 PS(민족 비하)와 PR(성매매 관련) 범주에 있는 단어와 그 복수형으로 정한다. 사전의 분류가 어색한 단어(예: retard는 PS)도 그대로 둔다. 과제마다 9개다.
- **그 밖의 단어:** 빈도순 100개. 불용어와 3자 미만은 뺀다.
- **미리 반대로 분류된 규칙:** 규칙 대상 단어 가운데 분류용 gold에서 부호가 음수로 선언된 것(대상 수로 Bonferroni 보정한 95%, 최소 30건). 지침은 이 단어를 양수 쪽으로 민다. 이 분류는 평가용 자료와 LLM 라벨을 쓰지 않는다.

## 5. 지표와 판정
- **뒤집힘, 잡음 기준, 안정성, 과제 통과:** WRENCH 확인의 정의와 같다. gold 구간과 LLM 구간이 모두 0을 포함하지 않고 부호가 반대면 뒤집힘이다(특징 수 × 2로 Bonferroni). 과제 통과 = 뒤집힘 수가 gold 대 gold 반분 200회의 95분위수보다 많고, bootstrap 200회의 95% 이상에서 유지되는 뒤집힘이 1개 이상.
- **지침 때문인 뒤집힘:** G에서 안정적으로 뒤집히고, N에서는 뒤집히지 않으며, 짝지은 bootstrap 400회의 97.5% 이상에서 G−N 이동이 gold 부호의 반대쪽인 단어.
- **분기**
  - `PASS_GUIDELINE`: G로 통과한 과제가 하나 이상이고, 그 과제에 지침 때문인 뒤집힘이 1개 이상.
  - `PASS_LLM`: G로 통과한 과제가 있으나 지침 때문인 뒤집힘이 없다.
  - `NOT_PASS`: G로 통과한 과제가 없다.
- **H1과의 관계:** 미리 반대로 분류된 {m}개 중 {k}개가 뒤집혔는지 함께 보고한다. H1의 "모두 뒤집힌다"를 만족했다고 쓰려면 두 과제 모두 k = m이고 m ≥ 1이어야 한다. 이 시험은 H1의 준수율 문턱을 정하지 않았으므로 H1의 검증으로 부르지 않는다.
- 부차: 단어별 gold, N, G의 양성 비율, N의 전체 결과, 특징별 추정값 전체.

## 6. 본문에 들어갈 문장 (결과를 보기 전에 고정)
값은 `out/summary.json`에서 옮긴다. 순서는 Davidson, HateXplain이다. 욕설은 본문에 적지 않는다. 위치는 Finding 1에서 WRENCH의 판정 문장(`The result fell short of the prespecified reversal criterion; in the pilot, reversals arose where a guideline rule opposed the gold-label association.`) 바로 뒤, `T1 makes that opposition a controlled factor` 앞이다. WRENCH의 0건 문장과 판정 문장은 붙여서 그대로 남긴다.
- **공통:** `In a second prespecified check, the pilot LLM labeled two public datasets under a hate-speech checklist published by other researchers~\cite{waseem2016}, chosen because its slur criterion differs from the datasets' label definitions. Against the datasets' human labels, {rG1} of {d1} (Davidson tweets) and {rG2} of {d2} (HateXplain) word attributions reversed sign, compared with {rN1} and {rN2} under a neutral prompt (Bonferroni-adjusted intervals). Of the slurs classified in advance on a separate gold split as opposing the checklist, {k1} of {m1} and {k2} of {m2} reversed.`
- **PASS_GUIDELINE 추가:** `Of the {rG1} and {rG2} reversals under the checklist, {s1} and {s2} were stable, were absent under the neutral prompt, and shifted away from the gold-label sign in at least 97.5\% of paired bootstrap comparisons.`
- **PASS_LLM 추가:** `Every reversal under the checklist also occurred under the neutral prompt, so this check does not attribute them to the checklist.`
- **NOT_PASS 추가:** `The result fell short of the prespecified reversal criterion.`
- PASS_LLM에서 N의 뒤집힘이 G의 뒤집힘을 모두 포함하지 않으면 추가 문장을 `Where the reversal criterion was met, no reversal satisfied the prespecified criterion for attribution to the checklist.`로 바꾼다.
- m이 두 과제 모두 0이면 세 번째 공통 문장을 `No slur was classified in advance as opposing the checklist.`로 바꾼다. 한 과제만 0이면 `On {dataset with m>0}, {k} of {m} slurs classified in advance on a separate gold split as opposing the checklist reversed; on {dataset with m=0}, no slur was so classified.`로 바꾼다.
- 통과한 과제가 하나뿐이어도 두 과제의 수를 모두 쓰고, 분기별 추가 문장 바로 앞에 `The prespecified reversal criterion was met on {passed dataset} only.`를 넣는다. 통과 여부는 `summary.json`의 `tasks.<과제>.G.passed`를 따른다. 쪽수가 넘치면 다른 문장을 줄인다.
- Summary와 제목의 주장을 넓히는 데 쓰지 않는다. 뒤집힘은 "같은 단어 집합을 조건으로 한 로지스틱 계수"에 관한 말이다.

## 7. 실행 규칙
- `--selftest` 통과. `SHA256SUMS`에 이 문서, 코드, 자료, `plan.json`을 고정하고, 이 대화의 맥락이 없는 검수자가 승인한 매니페스트 sha를 `APPROVED.txt`에 적은 뒤 `--label`, `--run`을 한 번씩 실행한다.
- 라벨링은 전송 오류가 난 글만 이어서 다시 요청한다. `out/`이 있으면 실행이 거부된다. `summary.json` 없이 중단되면 `out/`을 `out_failed_<k>/`로 옮기고 오류 원문과 시각을 `DEVIATIONS.md`에 적은 뒤 같은 코드로 다시 실행한다(무효 응답 5% 초과로 멈춘 경우는 다시 실행하지 않고 PI에게 보고한다). 라벨 파일의 마지막 줄이 중단으로 잘렸으면 그 줄만 지우고 `DEVIATIONS.md`에 적은 뒤 `--label`을 이어서 실행한다. 코드를 고치면 새 매니페스트로 다시 승인받고 `DEVIATIONS.md`에 적는다. `summary.json`이 생긴 뒤에는 다시 실행하지 않는다.
- 실행 뒤 비작성자가 라벨 파일에서 뒤집힘 수와 k, m을 다시 계산한다.
- 데이터셋 원문은 재배포하지 않는다. 공개는 PI 승인 뒤에 한다.
