"""핵심 로직 테스트. 실행: python -m pytest"""
import pandas as pd
import pytest

from src import config
from src.features import (add_history_features, add_labels, direction_from_y,
                          height_from_z, make_direction_X, make_goal_X,
                          natural_side, player_next_state, zone_candidates)
from src.load_data import extract_penalties


def test_direction_from_y():
    assert direction_from_y(36.5) == "left"
    assert direction_from_y(40.0) == "center"
    assert direction_from_y(43.5) == "right"
    # 골대 밖으로 빗나간 공도 방향은 정해진다
    assert direction_from_y(34.0) == "left"
    assert direction_from_y(46.0) == "right"


def test_height_from_z():
    assert height_from_z(0.2) == "low"
    assert height_from_z(2.0) == "high"
    assert height_from_z(3.5) == "high"  # 크로스바 위로 넘어간 공


def test_natural_side():
    assert natural_side("Right Foot") == "left"
    assert natural_side("Left Foot") == "right"


def _kicks(directions, player_id=1):
    y = {"left": 37.0, "center": 40.0, "right": 43.0}
    return pd.DataFrame({
        "player_id": [player_id] * len(directions),
        "player": [f"Player {player_id}"] * len(directions),
        "end_y": [y[d] for d in directions],
        "end_z": [0.3] * len(directions),
        "foot": ["Right Foot"] * len(directions),
    })


def test_history_uses_only_past_kicks():
    """과거 기록 특징에 자기 자신(정답)이 들어가면 안 된다."""
    df = add_history_features(add_labels(_kicks(["left", "left", "right"])))
    assert df["prior_n"].tolist() == [0, 1, 2]
    # +1 보정: (왼쪽 횟수 + 1) / (과거 킥 수 + 3)
    assert df["prior_left_rate"].tolist() == pytest.approx([1 / 3, 2 / 4, 3 / 5])
    assert df["prior_right_rate"].tolist() == pytest.approx([1 / 3, 1 / 4, 1 / 5])
    assert df["prev_direction"].tolist() == ["none", "left", "left"]


def test_history_is_per_player():
    df = pd.concat([_kicks(["left"], player_id=1), _kicks(["right"], player_id=2)])
    df = add_history_features(add_labels(df.reset_index(drop=True)))
    assert df["prior_n"].tolist() == [0, 0]


def test_player_next_state_counts_all_kicks():
    df = add_history_features(add_labels(_kicks(["left", "left", "right"])))
    state = player_next_state(df, 1)
    assert state["prior_n"] == 3
    assert state["prev_direction"] == "right"
    assert state["prior_left_rate"] == pytest.approx(3 / 6)


def test_feature_matrices_have_no_missing_values():
    df = add_history_features(add_labels(_kicks(["left", "center", "right"])))
    df = df.assign(is_shootout=0, shootout_kick_no=0, minute=50,
                   score_diff=0, shootout_score_diff=0)
    X = make_direction_X(df)
    assert not X.isna().any().any()

    cand = zone_candidates("Left Foot", is_shootout=True)
    G = make_goal_X(cand)
    assert len(G) == len(config.ZONES)
    assert G[[f"zone_{z}" for z in config.ZONES]].to_numpy().sum() == len(config.ZONES)
    # 왼발잡이는 오른쪽이 자연스러운 방향
    assert G["is_natural"].tolist() == [int(z.startswith("right")) for z in config.ZONES]


# ── 데이터 수집 로직 테스트 (가짜 이벤트로) ─────────────────────


def _event(index, etype, team, period=1, minute=10, **extra):
    e = {"id": f"e{index}", "index": index, "type": {"name": etype},
         "team": {"name": team}, "period": period, "minute": minute,
         "player": {"id": 99, "name": "Kicker"}}
    e.update(extra)
    return e


def _shot(index, team, shot_type="Open Play", outcome="Goal", period=1):
    return _event(index, "Shot", team, period=period, shot={
        "type": {"name": shot_type}, "outcome": {"name": outcome},
        "body_part": {"name": "Right Foot"}, "end_location": [120, 37.0, 0.3],
    })


MATCH = {
    "match_id": 1, "match_date": "2024-01-01", "kick_off": "20:00:00.000",
    "home_team": {"home_team_name": "A"}, "away_team": {"away_team_name": "B"},
    "competition": {"competition_name": "Test Cup"}, "season": {"season_name": "2024"},
}


def test_extract_penalties_tracks_score_before_kick():
    events = [
        _event(1, "Starting XI", "A"),
        _event(2, "Starting XI", "B"),
        _shot(3, "B"),                                  # B 1-0
        _event(4, "Own Goal For", "B"),                 # B 2-0 (A 선수 자책골)
        _shot(5, "A", shot_type="Penalty"),             # A가 0-2 상황에서 PK 골
        _shot(6, "B", shot_type="Penalty", outcome="Saved"),  # B가 2-1 상황에서 PK 실패
    ]
    rows = extract_penalties(events, MATCH)
    assert len(rows) == 2
    assert rows[0]["team"] == "A" and rows[0]["opponent"] == "B"
    assert rows[0]["score_diff"] == -2
    assert rows[1]["score_diff"] == 1
    assert rows[1]["is_goal"] == 0


def test_extract_penalties_shootout_order():
    events = [
        _event(1, "Starting XI", "A"),
        _event(2, "Starting XI", "B"),
        _shot(3, "A", shot_type="Penalty", period=5),
        _shot(4, "B", shot_type="Penalty", outcome="Saved", period=5),
        _shot(5, "A", shot_type="Penalty", period=5),
    ]
    rows = extract_penalties(events, MATCH)
    assert [r["shootout_kick_no"] for r in rows] == [1, 1, 2]
    assert [r["shootout_score_diff"] for r in rows] == [0, -1, 1]
    assert all(r["is_shootout"] == 1 for r in rows)
    assert all(r["score_diff"] == 0 for r in rows)  # 승부차기 골은 경기 스코어에 안 들어감
