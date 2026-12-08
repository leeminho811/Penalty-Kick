"""페널티킥 분석 웹앱.

실행:
    streamlit run app.py
"""
import json

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src import config
from src.features import load_penalties
from src.predict import analyze_player, load_models, player_list
from src.viz import direction_bars, goal_heatmap, shot_map

st.set_page_config(page_title="페널티킥 분석기", page_icon="⚽", layout="wide")


@st.cache_data
def get_data():
    return load_penalties()


@st.cache_resource
def get_models():
    return load_models()


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


# ── 데이터 / 모델 불러오기 ──────────────────────────────────────
if not config.PENALTIES_CSV.exists():
    st.error("데이터가 없어요. 터미널에서 `python -m src.load_data` 를 먼저 실행하세요.")
    st.stop()
df = get_data()
try:
    models = get_models()
except FileNotFoundError:
    st.error("학습된 모델이 없어요. 터미널에서 `python -m src.train` 을 먼저 실행하세요.")
    st.stop()

# ── 사이드바: 선수와 상황 고르기 ─────────────────────────────────
players = player_list(df)
with st.sidebar:
    st.header("선수 선택")
    min_kicks = st.slider("최소 킥 수", 1, 10, 3,
                          help="기록이 너무 적은 선수는 목록에서 뺍니다")
    shown = players[players["n"] >= min_kicks]
    pid = st.selectbox(
        "선수", shown["player_id"],
        format_func=lambda i: "{} ({}번)".format(
            *shown.loc[shown.player_id == i, ["player", "n"]].iloc[0]),
    )

    st.header("상황")
    mode = st.radio("킥 상황", ["정규시간/연장", "승부차기"], horizontal=True)
    is_shootout = mode == "승부차기"
    if is_shootout:
        kick_no = st.slider("몇 번째 키커?", 1, 7, 1)
        so_diff = st.slider("승부차기 점수 차 (우리 - 상대)", -3, 3, 0)
        minute, score_diff = 120, 0
    else:
        minute = st.slider("경기 시간 (분)", 1, 120, 60)
        score_diff = st.slider("점수 차 (우리 - 상대)", -3, 3, 0)
        kick_no, so_diff = 1, 0

result = analyze_player(df, models, pid, is_shootout=is_shootout, minute=minute,
                        score_diff=score_diff, shootout_kick_no=kick_no,
                        shootout_score_diff=so_diff)
state = result["state"]

# ── 본문 ────────────────────────────────────────────────────────
st.title("⚽ 페널티킥 분석기")
st.subheader(state["player"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("페널티킥 기록", f"{state['prior_n']}번")
c2.metric("성공률", f"{result['conversion']:.0%}",
          f"{result['conversion'] - df.is_goal.mean():+.0%} (전체 평균 대비)")
c3.metric("주발", "왼발" if state["foot"] == "Left Foot" else "오른발")
c4.metric("자연스러운 방향", config.DIRECTION_KO[result["natural_side"]])

left, right = st.columns(2)
with left:
    st.markdown("#### 과거 킥 위치")
    show(shot_map(result["kicks"]))
    st.caption("키커가 골대를 바라보는 시점. 초록 = 골, 빨강 = 실패")
    hist = result["history"]
    total = sum(hist.values())
    st.write(" · ".join(f"{config.DIRECTION_KO[d]} {n}번 ({n / total:.0%})"
                        for d, n in hist.items()))

with right:
    st.markdown("#### 🧤 골키퍼 입장: 어디로 올까?")
    show(direction_bars(result["direction_probs"]))
    st.write(f"모델 예측: **{config.DIRECTION_KO[result['keeper_guess']]}** 확률이 가장 높음")
    st.caption("※ 프로 선수는 일부러 방향을 섞어서 차기 때문에, 방향 예측 정확도는 "
               "50% 안팎입니다 (무작위로 찍으면 33%). 아래 '모델 성능'을 참고하세요.")

st.markdown("#### 🎯 키커 입장: 어디로 차면 잘 들어갈까?")
_, mid, _ = st.columns([1, 3, 1])
with mid:
    show(goal_heatmap(result["goal_probs"], highlight=result["best_zone"]))
    st.write(f"추천 구역: **{config.zone_ko(result['best_zone'])}** "
             f"(예상 성공률 {result['goal_probs'][result['best_zone']]:.0%})")
    st.caption("현재 득점 모델은 '구역 + 주발 + 승부차기 여부'만 봅니다. "
               "같은 주발의 선수는 결과가 같아요. → 2단계에서 개선할 부분")

with st.expander("과거 킥 목록"):
    table = result["kicks"][["match_date", "competition", "opponent", "minute",
                             "zone", "outcome"]].copy()
    table["match_date"] = table["match_date"].dt.date
    table["zone"] = table["zone"].map(config.zone_ko)
    st.dataframe(table.iloc[::-1], hide_index=True)

metrics_file = config.MODELS_DIR / "metrics.json"
if metrics_file.exists():
    with st.expander("모델 성능 (교차검증)"):
        m = json.loads(metrics_file.read_text(encoding="utf-8"))
        def fmt(table):
            return table.apply(lambda col: col.map(
                lambda v: "-" if pd.isna(v) else f"{v:.3f}"))

        st.write("방향 모델 (정확도가 높을수록, log loss가 낮을수록 좋음)")
        st.dataframe(fmt(pd.DataFrame(m["direction"]["cv"]).T[["accuracy", "log_loss"]]))
        st.write("득점 모델 (AUC 0.5 = 찍기 수준)")
        st.dataframe(fmt(pd.DataFrame(m["goal"]["cv"]).T[["log_loss", "brier", "auc"]]))

st.divider()
st.caption(f"데이터: StatsBomb Open Data · 페널티킥 {len(df)}개 · 선수 {len(players)}명")
