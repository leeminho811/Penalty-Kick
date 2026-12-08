# ⚽ 페널티킥 분석기 (Penalty Kick Analyzer)

머신러닝으로 페널티킥을 두 가지 입장에서 분석하는 프로젝트입니다.

| 입장 | 질문 | 모델 |
|---|---|---|
| 🧤 골키퍼 | 이 키커는 **어디로** 찰까? (왼쪽/가운데/오른쪽) | 방향 분류 모델 |
| 🎯 키커 | **어디로** 차면 골이 될 확률이 가장 높을까? (6구역) | 득점 확률 모델 |

지금은 **1단계(경기 기록 기반)** 까지 완성되어 있습니다. 2단계(영상에서 자세 분석)는 [다음 단계](#다음-단계-아이디어)를 참고하세요.

![메시 분석 예시](docs/example_messi.png)

---

## 빠르게 시작하기

```bash
# 1. 라이브러리 설치 (가상환경 권장)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. 모델 학습 (10초 정도)
python -m src.train

# 3. 웹앱 실행 → 브라우저가 열림
streamlit run app.py
```

`data/penalties.csv` 가 이미 들어 있어서 데이터 다운로드 없이 바로 학습할 수 있습니다.

### 다른 명령어

```bash
python -m src.load_data                 # 데이터 새로 받기 (남자 대회 전체, 몇 분 걸림)
python -m src.load_data --preset small  # 최근 국제대회만 (빠름)
python -m src.eda                       # 데이터 탐색: 통계 출력 + 그래프 저장 (outputs/)
python -m src.predict --player Messi    # 선수 한 명 분석 (터미널)
python -m src.predict --player Kane --shootout --kick-no 1
python -m pytest                        # 테스트
```

---

## 폴더 구조

```
Penalty-Kick/
├── app.py                # Streamlit 웹앱
├── data/
│   └── penalties.csv     # 페널티킥 1032개 (load_data.py 가 만든 파일)
├── src/
│   ├── config.py         # 설정값 (골대 좌표, 구역 경계, 대회 목록)
│   ├── load_data.py      # StatsBomb에서 페널티킥만 뽑아 CSV로 저장
│   ├── features.py       # 정답(라벨) + 입력값(특징) 만들기
│   ├── train.py          # 모델 학습 / 교차검증 / 저장
│   ├── predict.py        # 선수 분석 (앱과 터미널에서 공통으로 사용)
│   ├── eda.py            # 데이터 탐색 + 그래프
│   └── viz.py            # 골대 그림 그리기
├── tests/                # 테스트 코드
├── models/               # 학습된 모델 (train.py 실행 시 생성)
└── outputs/              # 그래프 이미지 (eda.py, predict.py 실행 시 생성)
```

---

## 어떻게 동작하나

### 1. 데이터 (`load_data.py`)

[StatsBomb Open Data](https://github.com/statsbomb/open-data)의 남자 대회 경기 2651개에서 페널티킥 슛만 골라냈습니다
(월드컵, 유로, 코파, 챔스, 2015/16 유럽 5대 리그, 메시 시절 라리가 등).

한 줄 = 페널티킥 하나이고, 저장하는 값은 다음과 같습니다.
- 누가(선수, 팀, 골키퍼), 언제(날짜, 분, 승부차기 여부와 순번)
- 킥 직전 스코어
- 사용한 발
- **공이 골대 어디로 갔는지** (`end_y`: 가로, `end_z`: 높이)
- 결과 (골 / 선방 / 골대 / 빗나감)

### 2. 라벨 (`features.py`)

골대를 키커 시점에서 나눕니다.

```
        Kicker's left          Kicker's right
       ┌─────────┬─────────┬─────────┐
  high │left_high│center_hi│right_hig│
       ├─────────┼─────────┼─────────┤
  low  │left_low │center_lo│right_low│
       └─────────┴─────────┴─────────┘
```

- **방향** (3개): 골대 폭을 3등분 → `left / center / right`
- **구역** (6개): 방향 × 높이(골대 높이의 절반 기준) → `left_low` 등

### 3. 특징 — 차기 전에 알 수 있는 정보만

| 특징 | 설명 |
|---|---|
| `is_right_foot` | 오른발잡이인가 |
| `is_shootout`, `shootout_kick_no` | 승부차기인가, 몇 번째 키커인가 |
| `minute`, `score_diff` | 경기 시간, 점수 차 |
| `prior_left_rate` 등 | 그 선수가 **이전에** 각 방향으로 찬 비율 |
| `prev_left` 등 | 그 선수의 **직전** 킥 방향 |

⚠️ **데이터 누수 주의**: 선수 기록은 "그 킥 이전" 것만 셉니다. 자기 자신이 포함되면 정답을 미리 보고 맞히는 셈이 됩니다.
이 부분은 `tests/test_features.py` 로 검사합니다.

### 4. 모델과 평가 (`train.py`)

- 비교한 방법
  - 기준선 2개: 가장 흔한 방향 찍기, 주발의 자연스러운 방향 찍기
  - 규칙 1개: 선수 습관
  - 머신러닝 2개: 로지스틱 회귀, 랜덤포레스트
- **5겹 교차검증**으로 평가했고, 같은 경기의 킥은 같은 묶음에 넣었습니다.
- 성능 지표
  - 정확도: 맞힌 비율
  - log loss: 확률을 얼마나 잘 맞혔나. 낮을수록 좋음

---

## 결과 (1단계)

### 방향 예측: 생각보다 어렵다

| 방법 | 정확도 |
|---|---|
| 무작위로 찍기 | 33% |
| 가장 흔한 방향(왼쪽)만 찍기 | 46.9% |
| 선수 습관 (제일 많이 찬 방향) | 48.2% |
| 랜덤포레스트 | 49.8% |
| 로지스틱 회귀 | 50.2% |
| **주발의 자연스러운 방향 찍기** | **51.6%** |

- 가장 중요한 특징은 **주발**입니다. 섞었을 때 성능이 떨어지는 정도로 측정한 중요도에서 압도적인 1위였습니다.
- 선수의 과거 방향 기록이나 스코어 같은 나머지 특징은 거의 도움이 되지 않았습니다.
- 그 이유는 프로 선수들이 **골키퍼에게 읽히지 않으려고 일부러 방향을 섞어서 차기 때문**입니다.
  게임이론의 **혼합 전략**과 같고, 실제로 축구 페널티킥 데이터로 이를 검증한 연구도 있습니다 (Palacios-Huerta, 2003, "Professionals Play Minimax").
- 같은 선수가 직전 킥과 같은 방향으로 찬 비율도 42%로, 무작위 수준이었습니다.

![주발별 방향](docs/direction_by_foot.png)

### 구역별 성공률: 위쪽 구석이 가장 잘 들어간다

![구역별 성공률](docs/zone_success.png)

- 위쪽 구석(81~86%)이 아래쪽(69~74%)보다 성공률이 높았습니다.
  - 골키퍼가 막기 어렵기 때문입니다.
  - 대신 빗나갈 위험이 있고, 위로 찬 킥은 전체의 28%뿐입니다.
- 승부차기 성공률(68.5%)은 정규시간(76.5%)보다 낮았습니다. 압박감 때문일 수 있습니다.
- 득점 모델(로지스틱 회귀)은 기준선보다 조금 나은 수준입니다 (AUC 0.60).

---

## 다음 단계 아이디어

**1단계 개선**
- [ ] 득점 모델에 선수 개인 특성 넣기 (지금은 같은 주발이면 결과가 같음)
- [ ] 골키퍼 특징 추가 (골키퍼별 선방률, 주로 뛰는 방향)
- [ ] 여자 대회 데이터도 써보기: `python -m src.load_data --preset all`
- [ ] 다른 모델 실험 (XGBoost, `train.py`의 `direction_candidates()`에 추가)
- [ ] 방향을 3구역에서 6구역으로 늘려 예측해보기

**2단계: 영상 기반**
- [ ] MediaPipe Pose 로 키커 관절 좌표 추출
- [ ] 디딤발 방향, 골반과 어깨 각도, 도움닫기 각도로 방향 예측
- [ ] 직접 찍은 영상 100~200개로 데이터 만들기

---

## 데이터 출처

Data provided by [StatsBomb](https://statsbomb.com/) — [StatsBomb Open Data](https://github.com/statsbomb/open-data).
StatsBomb 오픈 데이터는 출처를 밝히는 조건으로 무료로 쓸 수 있습니다. 발표 자료에도 출처를 꼭 적어 주세요.
