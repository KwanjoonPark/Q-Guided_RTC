# First prompt for an agent session on the new server

The project lead pastes the text below as the first message of a Claude session on the A6000 server, after cloning
this repository as `q-guided_rtc/` inside an empty workspace directory and starting the session **in that workspace
directory** (the parent of the repository: `outputs/`, `third_party/` and the other workspace directories are created
next to the clone). Fill in the two bracketed lines first. The prompt is in Korean because the project lead and the
agent talk in Korean; what it asks for is specified in `docs/handoff.md` (§3, §9, §14).

```text
이 폴더는 연구 workspace의 루트이고, 저장소는 방금 ./q-guided_rtc 에 clone했어.
지금까지의 실험은 V100 서버에서 했고, 너무 느려서 이 서버(RTX A6000)로 옮기는 중이야.
너는 이전 대화의 맥락이 전혀 없으니, 아래 문서를 먼저 읽고 시작해. 대화는 한국어로, 저장소 안의 문서는 영어로 써.

## 1. 먼저 읽을 것 (이 순서로)
- q-guided_rtc/CLAUDE.md, q-guided_rtc/AGENTS.md : 저장소 규칙. 반드시 지켜.
- q-guided_rtc/docs/handoff.md : 이전 서버에서 넘긴 인수인계 문서. 특히 3절(환경), 9절(하드웨어 의존성),
  14절(이 서버에서 재현할 실험과 그 규칙)을 꼼꼼히 읽어.
- 필요할 때 q-guided_rtc/README.md, 각 실험 README, docs/known_issues.md, docs/decisions.md.

## 2. 목표
(a) 이 서버에서 EXP000, EXP002, EXP006, EXP007, EXP011을 재현하는 것.
    handoff.md 14절에 적힌 대로 EXP005와 EXP010의 4개 조건도 의존 관계 때문에 함께 필요해.
(b) EXP000, 002, 006, 007은 예전 체크포인트(lerobot/smolvla_libero)로 한 실험이야. 같은 설계를 QGF / AGF가 쓰는
    공식 체크포인트(HuggingFaceVLA/smolvla_libero)로도 돌리고 싶어 (handoff.md §14.6).
    이건 재현이 아니라 새 실험이니, 새 Experiment ID와 새 설정 파일로 만들어.

## 3. 1단계: 내 승인 없이 진행해도 되는 것
1) 서버 점검 (설치 전에): GPU 종류·개수·driver, 다른 사용자의 프로세스, 디스크 여유, uv와 git 유무.
2) 환경 구성: handoff.md §3.2 절차. setup 스크립트의 AGF clone과 공식 정책 다운로드 단계는
   이전 서버에서 처음부터 실행해 본 적이 없으니 출력을 확인해.
   uv.lock의 버전(torch 포함)은 바꾸지 마. 바꾸지 않으면 안 되면 멈추고 보고해.
3) 검증: unit test, smoke test.
4) 지연 측정: handoff.md 9절의 latency benchmark. 두 정책(450M, 605M) 모두.
5) EXP000 실행 (30 episodes).
6) EXP002 실행 (ideal sync, 1,200 episodes). 지연과 무관하니 바로 돌려도 돼.
7) 공식 체크포인트로 ideal sync horizon sweep 실행 (EXP002와 같은 설계: S50 / S25 / S10, 1,200 episodes).
   새 Experiment ID로 등록하고 설정 파일을 새로 만들어. 이것도 지연과 무관해.
내가 이 서버로 복사한 데이터: [예: 없음 / outputs_v100/ 에 V100 기록]
GPU 사용 조건: [예: 4개 모두 사용 가능 / 0번은 다른 사람이 씀]

## 4. 1단계가 끝나면 (또는 EXP002가 도는 동안) 보고하고 내 결정을 기다릴 것
- 지연 표: 샘플링 방식별 chunk 지연 시간과 지연 step 수 d = ceil(지연 × 20 Hz)를 V100 수치와 나란히.
- 나머지 실험(EXP005, 006, 007, EXP010의 4개 조건, EXP011)의 실행 계획:
  · 지연을 이 서버의 측정값으로 할 때와 V100 값으로 고정할 때 각각 무엇이 달라지는지
  · 새로 정해야 하는 설정값(initial_delay 등)과 그 근거
  · 순서, episode 수, 예상 소요 시간
- 공식 체크포인트로 EXP006, EXP007의 설계를 돌리는 계획: 새 Experiment ID, 설정 파일,
  분석 코드를 복사하지 않고 재사용하는 방법 (handoff.md §14.6).
- EXP000, EXP002, 그리고 공식 체크포인트 sweep의 결과를 V100 값(handoff.md §14.5, §14.6)과 비교한 표.
이 보고에 내가 답하기 전에는 측정 지연을 쓰는 실험을 시작하지 마.

## 5. 제약
- V100의 기록을 덮어쓰지 마 (handoff.md §14.3): 실행 결과는 이 서버의 outputs/ 에만,
  표와 figure는 --reports-dir reports/a6000 으로 따로. 기존 reports/ 와 V100용 설정 파일은 그대로 둬.
- V100에서 측정한 조건과 이 서버의 조건을 짝지어 비교하지 마.
- sudo와 시스템 전역 설치는 금지. uv가 없으면 사용자 영역에 설치하는 것은 괜찮아.
- third_party/ 는 수정 금지. 실행 결과는 지우거나 덮어쓰지 마.
- 측정 지연을 쓰는 실험은 GPU당 job 1개.
- 실행 전에 commit하고, 실행 중에는 추적 중인 파일을 수정하지 마.
- commit은 종류별(코드 / 보고서 / 문서)로 나누고, git push는 내가 요청할 때만.
- 다른 사용자의 프로세스는 건드리지 말고, GPU는 nvidia-smi로 확인한 뒤 써.
- 모르는 값은 추측하지 말고 TBD로 둬. 막히면 우회하지 말고 무엇이 막혔는지 보고해.

## 6. 기록
이 서버의 사양과 측정값은 docs/environment.md에 새 절로, 진행 내용은 docs/research_log.md와
docs/handoff.md에, 재현 결과는 각 실험 README의 "Reproduction on the A6000 server" 절에 적어.
```
