"""정답(라벨)과 모델 입력값(특징)을 만드는 곳.

핵심 규칙: 특징에는 '그 킥을 차기 전에 알 수 있는 정보'만 넣는다.
(예: 선수의 과거 기록은 그 킥 이전 기록만 센다 → 데이터 누수 방지)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

# ── 1. 라벨 만들기 ──────────────────────────────────────────────


def direction_from_y(y: float) -> str:
    """골대 가로 좌표 y → 키커 기준 방향 (left / center / right)."""
    if y < config.LEFT_EDGE:
        return "left"
    if y > config.RIGHT_EDGE:
        return "right"
    return "center"


def height_from_z(z: float) -> str:
    """골대 세로 좌표 z → high / low."""
    return "high" if z >= config.HIGH_LOW_EDGE else "low"


def natural_side(foot: str) -> str:
    """주발 기준 '자연스러운 방향'.

    오른발잡이는 몸을 열면서 차기 편한 자기 왼쪽, 왼발잡이는 오른쪽.
    """
    return "right" if foot == "Left Foot" else "left"


def load_penalties(path=config.PENALTIES_CSV) -> pd.DataFrame:
    """CSV를 읽고 라벨 + 선수 과거 기록 특징까지 붙여서 돌려준다."""
    df = pd.read_csv(path)
    df = df.dropna(subset=["end_y", "end_z"]).copy()
    df["match_date"] = pd.to_datetime(df["match_date"])
    df = df.sort_values(["match_date", "kick_off", "match_id", "event_index"])
    df = df.reset_index(drop=True)
    df = add_labels(df)
    df = add_history_features(df)
    return df


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["direction"] = df["end_y"].map(direction_from_y)
    df["height"] = df["end_z"].map(height_from_z)
    df["zone"] = df["direction"] + "_" + df["height"]
    df["natural_side"] = df["foot"].map(natural_side)
    df["is_natural"] = (df["direction"] == df["natural_side"]).astype(int)
    return df


# ── 2. 선수 과거 기록 특징 ──────────────────────────────────────


def smoothed_rate(count, n):
    """과거 비율. 기록이 적을 때 극단값(0%, 100%)이 안 나오도록 +1 보정."""
    return (count + 1) / (n + len(config.DIRECTIONS))


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """각 킥마다 '그 킥 이전까지' 그 선수의 방향 기록을 센다.

    df는 시간순으로 정렬돼 있어야 한다.
    """
    df = df.copy()
    by_player = df.groupby("player_id")
    df["prior_n"] = by_player.cumcount()
    for d in config.DIRECTIONS:
        is_d = (df["direction"] == d).astype(int)
        # cumsum은 자기 자신을 포함하므로 자기 자신을 빼준다
        prior_count = is_d.groupby(df["player_id"]).cumsum() - is_d
        df[f"prior_{d}_rate"] = smoothed_rate(prior_count, df["prior_n"])
    df["prev_direction"] = by_player["direction"].shift(1).fillna("none")
    return df


def player_next_state(df: pd.DataFrame, player_id) -> dict:
    """한 선수의 '다음 킥' 직전 상태 (지금까지의 모든 기록 기준)."""
    kicks = df[df["player_id"] == player_id]
    n = len(kicks)
    state = {
        "player_id": player_id,
        "player": kicks["player"].iloc[-1] if n else None,
        "foot": kicks["foot"].mode().iloc[0] if n else "Right Foot",
        "prior_n": n,
        "prev_direction": kicks["direction"].iloc[-1] if n else "none",
    }
    for d in config.DIRECTIONS:
        state[f"prior_{d}_rate"] = smoothed_rate((kicks["direction"] == d).sum(), n)
    return state


# ── 3. 모델 입력 행렬 ───────────────────────────────────────────
# 학습할 때와 예측할 때 '같은 함수'로 특징을 만들어야 실수가 없다.

DIRECTION_FEATURES = [
    "is_right_foot",
    "is_shootout",
    "shootout_kick_no",
    "minute",
    "score_diff",
    "shootout_score_diff",
    "prior_n_log",
    "prior_left_rate",
    "prior_center_rate",
    "prior_right_rate",
    "prev_left",
    "prev_center",
    "prev_right",
]


def make_direction_X(df: pd.DataFrame) -> pd.DataFrame:
    """방향 예측 모델(골키퍼 입장: 어디로 올까?)의 입력."""
    X = pd.DataFrame(index=df.index)
    X["is_right_foot"] = (df["foot"] == "Right Foot").astype(int)
    X["is_shootout"] = df["is_shootout"].astype(int)
    X["shootout_kick_no"] = df["shootout_kick_no"].clip(0, 10)
    X["minute"] = df["minute"].clip(0, 130)
    X["score_diff"] = df["score_diff"].clip(-3, 3)
    X["shootout_score_diff"] = df["shootout_score_diff"].clip(-3, 3)
    X["prior_n_log"] = np.log1p(df["prior_n"])
    for d in config.DIRECTIONS:
        X[f"prior_{d}_rate"] = df[f"prior_{d}_rate"]
        X[f"prev_{d}"] = (df["prev_direction"] == d).astype(int)
    return X[DIRECTION_FEATURES]


GOAL_FEATURES = [f"zone_{z}" for z in config.ZONES] + [
    "is_natural",
    "is_shootout",
]


def make_goal_X(df: pd.DataFrame) -> pd.DataFrame:
    """득점 확률 모델(키커 입장: 여기로 차면 들어갈까?)의 입력.

    df에는 zone, direction, foot, is_shootout 이 있어야 한다.
    """
    X = pd.DataFrame(index=df.index)
    for z in config.ZONES:
        X[f"zone_{z}"] = (df["zone"] == z).astype(int)
    X["is_natural"] = (df["direction"] == df["foot"].map(natural_side)).astype(int)
    X["is_shootout"] = df["is_shootout"].astype(int)
    return X[GOAL_FEATURES]


def zone_candidates(foot: str, is_shootout: bool) -> pd.DataFrame:
    """6구역 각각으로 찬다고 가정한 6행짜리 표 (추천 계산용)."""
    rows = []
    for zone in config.ZONES:
        direction, height = zone.split("_")
        rows.append({"zone": zone, "direction": direction, "height": height,
                     "foot": foot, "is_shootout": int(is_shootout)})
    return pd.DataFrame(rows)
