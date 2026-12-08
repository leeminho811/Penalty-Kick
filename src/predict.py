"""선수 한 명을 분석한다. (Streamlit 앱도 이 파일의 함수를 같이 쓴다)

사용법:
    python -m src.predict --player "Messi"
    python -m src.predict --player "Kane" --shootout --kick-no 1
    python -m src.predict --player "Ronaldo" --minute 85 --score-diff -1

결과 그림은 outputs/ 폴더에 저장된다.
"""
from __future__ import annotations

import argparse
import re
import unicodedata

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from src import config
from src.features import (load_penalties, make_direction_X, make_goal_X,
                          natural_side, player_next_state, zone_candidates)
from src.viz import direction_bars, goal_heatmap, shot_map


def load_models() -> dict:
    paths = {
        "direction": config.MODELS_DIR / "direction_model.joblib",
        "goal": config.MODELS_DIR / "goal_model.joblib",
    }
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "학습된 모델이 없어요. 먼저 `python -m src.train` 을 실행하세요.\n"
            + "\n".join(missing))
    return {name: joblib.load(path) for name, path in paths.items()}


def _plain(text: str) -> str:
    """악센트 제거 + 소문자 (예: 'Andrés' -> 'andres') — 이름 검색용."""
    text = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in text if not unicodedata.combining(c)).lower()


def player_list(df: pd.DataFrame) -> pd.DataFrame:
    """선수별 킥 수 (많은 순)."""
    return (df.groupby("player_id")
              .agg(player=("player", "last"), n=("player", "size"),
                   team=("team", "last"))
              .sort_values("n", ascending=False)
              .reset_index())


def find_players(df: pd.DataFrame, query: str) -> pd.DataFrame:
    players = player_list(df)
    q = _plain(query)
    return players[players["player"].map(_plain).str.contains(q, regex=False)]


def analyze_player(df: pd.DataFrame, models: dict, player_id,
                   is_shootout: bool = False, minute: int = 60, score_diff: int = 0,
                   shootout_kick_no: int = 1, shootout_score_diff: int = 0) -> dict:
    """선수의 다음 킥을 분석한다.

    - direction_probs: 골키퍼 입장에서 본 방향 예측 확률
    - goal_probs:      키커 입장에서 본 구역별 예상 성공률
    """
    state = player_next_state(df, player_id)
    kicks = df[df["player_id"] == player_id]

    # 방향 예측: 학습 때와 같은 함수(make_direction_X)로 입력을 만든다
    situation = {
        "is_shootout": int(is_shootout),
        "shootout_kick_no": shootout_kick_no if is_shootout else 0,
        "minute": 120 if is_shootout else minute,
        "score_diff": 0 if is_shootout else score_diff,
        "shootout_score_diff": shootout_score_diff if is_shootout else 0,
    }
    row = pd.DataFrame([{**state, **situation}])
    dir_model = models["direction"]["model"]
    proba = dir_model.predict_proba(make_direction_X(row))[0]
    direction_probs = {d: float(p) for d, p in zip(dir_model.classes_, proba)}

    # 구역별 성공률: 6구역 각각으로 찼다고 가정하고 득점 모델에 넣는다
    cand = zone_candidates(state["foot"], is_shootout)
    goal_p = models["goal"]["model"].predict_proba(make_goal_X(cand))[:, 1]
    goal_probs = {z: float(p) for z, p in zip(cand["zone"], goal_p)}

    history = kicks["direction"].value_counts().reindex(config.DIRECTIONS, fill_value=0)
    return {
        "state": state,
        "kicks": kicks,
        "natural_side": natural_side(state["foot"]),
        "history": history.to_dict(),
        "conversion": float(kicks["is_goal"].mean()) if len(kicks) else None,
        "direction_probs": direction_probs,
        "keeper_guess": max(direction_probs, key=direction_probs.get),
        "goal_probs": goal_probs,
        "best_zone": max(goal_probs, key=goal_probs.get),
    }


def report_figure(result: dict):
    """분석 결과를 그림 한 장(3칸)으로."""
    name = result["state"]["player"]
    fig, axes = plt.subplots(3, 1, figsize=(7, 10.5),
                             gridspec_kw={"height_ratios": [1.1, 0.9, 1.1]})
    shot_map(result["kicks"], title=f"{name}: past penalties ({len(result['kicks'])})",
             ax=axes[0])
    direction_bars(result["direction_probs"],
                   title="Goalkeeper view: predicted direction", ax=axes[1])
    goal_heatmap(result["goal_probs"], title="Kicker view: expected success by zone",
                 highlight=result["best_zone"], ax=axes[2])
    fig.tight_layout()
    return fig


def print_report(result: dict):
    s = result["state"]
    foot_ko = "왼발" if s["foot"] == "Left Foot" else "오른발"
    print(f"\n■ {s['player']}  ({foot_ko}잡이, 자연스러운 방향: "
          f"{config.DIRECTION_KO[result['natural_side']]})")
    print(f"  기록: {s['prior_n']}번 차서 성공률 {result['conversion']:.0%}")
    print("  방향:", ", ".join(f"{config.DIRECTION_KO[d]} {n}번"
                              for d, n in result["history"].items()))

    print("\n[골키퍼 입장] 다음 킥 방향 예측")
    for d in config.DIRECTIONS:
        print(f"  {config.DIRECTION_KO[d]:<4} {result['direction_probs'][d]:.0%}")
    print(f"  → 골키퍼 추천 방향: {config.DIRECTION_KO[result['keeper_guess']]}")

    print("\n[키커 입장] 구역별 예상 성공률")
    for z, p in sorted(result["goal_probs"].items(), key=lambda t: -t[1]):
        print(f"  {config.zone_ko(z):<8} {p:.0%}")
    print(f"  → 추천: {config.zone_ko(result['best_zone'])}")


def main():
    parser = argparse.ArgumentParser(description="선수 페널티킥 분석")
    parser.add_argument("--player", required=True, help="선수 이름 일부 (예: Messi)")
    parser.add_argument("--shootout", action="store_true", help="승부차기 상황")
    parser.add_argument("--kick-no", type=int, default=1, help="승부차기 몇 번째 키커인지")
    parser.add_argument("--minute", type=int, default=60, help="경기 시간 (정규시간일 때)")
    parser.add_argument("--score-diff", type=int, default=0, help="우리팀 - 상대팀 점수")
    args = parser.parse_args()

    df = load_penalties()
    models = load_models()
    found = find_players(df, args.player)
    if found.empty:
        print(f"'{args.player}' 선수를 찾을 수 없어요.")
        return
    if len(found) > 1:
        print("여러 명이 검색됐어요. 킥 수가 가장 많은 선수로 분석합니다:")
        for _, r in found.head(5).iterrows():
            print(f"  - {r['player']} ({r['team']}, {r['n']}번)")

    pid = found.iloc[0]["player_id"]
    result = analyze_player(df, models, pid, is_shootout=args.shootout, minute=args.minute,
                            score_diff=args.score_diff, shootout_kick_no=args.kick_no)
    print_report(result)

    config.OUTPUTS_DIR.mkdir(exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", _plain(result["state"]["player"])).strip("_")
    out = config.OUTPUTS_DIR / f"player_{slug}.png"
    fig = report_figure(result)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"\n그림 저장: {out}")


if __name__ == "__main__":
    main()
