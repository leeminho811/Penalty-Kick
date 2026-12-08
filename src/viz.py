"""골대 그림 그리기 (키커가 골대를 바라보는 시점).

그래프 글자는 영어로 둔다. 한글은 컴퓨터마다 폰트가 없으면 네모(□)로 깨지기 때문.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # 창 없이 그림 파일로 저장 (서버/Streamlit 에서도 동작)
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from src import config

DIR_LABEL = {"left": "Left", "center": "Center", "right": "Right"}

_X_EDGES = {
    "left": (config.GOAL_LEFT_POST_Y, config.LEFT_EDGE),
    "center": (config.LEFT_EDGE, config.RIGHT_EDGE),
    "right": (config.RIGHT_EDGE, config.GOAL_RIGHT_POST_Y),
}
_Y_EDGES = {
    "low": (0, config.HIGH_LOW_EDGE),
    "high": (config.HIGH_LOW_EDGE, config.GOAL_HEIGHT),
}


def _draw_frame(ax):
    """골대 틀 + 바닥선."""
    l, r, h = config.GOAL_LEFT_POST_Y, config.GOAL_RIGHT_POST_Y, config.GOAL_HEIGHT
    ax.plot([l, l, r, r], [0, h, h, 0], color="black", linewidth=4, zorder=5)
    ax.axhline(0, color="#4a7c3a", linewidth=3, zorder=4)
    ax.set_xlim(l - 1.5, r + 1.5)
    ax.set_ylim(-0.3, h + 1.0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def goal_heatmap(values: dict[str, float], title: str = "", highlight: str | None = None,
                 cmap: str = "RdYlGn", vmin: float = 0.5, vmax: float = 0.9,
                 ax=None):
    """6구역(zone)별 값을 골대 위에 색으로 칠한다.

    values: {"left_low": 0.78, ...}  (0~1 사이 확률)
    highlight: 테두리로 강조할 구역 (예: 추천 구역)
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 3.4))
    else:
        fig = ax.figure
    colormap = plt.get_cmap(cmap)
    norm = plt.Normalize(vmin=vmin, vmax=vmax)

    for zone in config.ZONES:
        direction, height = zone.split("_")
        x0, x1 = _X_EDGES[direction]
        y0, y1 = _Y_EDGES[height]
        value = values.get(zone)
        color = colormap(norm(value)) if value is not None else "#eeeeee"
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=color,
                               edgecolor="white", linewidth=2, zorder=2))
        if value is not None:
            r, g, b, _ = color
            dark = 0.299 * r + 0.587 * g + 0.114 * b < 0.5   # 배경이 어두우면 흰 글씨
            ax.text((x0 + x1) / 2, (y0 + y1) / 2, f"{value:.0%}", ha="center",
                    va="center", fontsize=15, fontweight="bold", zorder=6,
                    color="white" if dark else "black")
        if zone == highlight:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                   edgecolor="#1f3fff", linewidth=4, zorder=7))

    _draw_frame(ax)
    ax.text(config.GOAL_LEFT_POST_Y, -0.25, "Kicker's left", ha="left", va="top", fontsize=9)
    ax.text(config.GOAL_RIGHT_POST_Y, -0.25, "Kicker's right", ha="right", va="top", fontsize=9)
    if title:
        ax.set_title(title, fontsize=12)
    fig.tight_layout()
    return fig


def shot_map(kicks, title: str = "", ax=None):
    """실제 킥이 골대 어디로 갔는지 점으로 찍는다 (초록=골, 빨강=실패)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 3.4))
    else:
        fig = ax.figure
    # 3등분 경계선
    for x in (config.LEFT_EDGE, config.RIGHT_EDGE):
        ax.plot([x, x], [0, config.GOAL_HEIGHT], color="#cccccc", linestyle="--", zorder=1)
    ax.plot([config.GOAL_LEFT_POST_Y, config.GOAL_RIGHT_POST_Y],
            [config.HIGH_LOW_EDGE] * 2, color="#cccccc", linestyle="--", zorder=1)

    goals = kicks[kicks["is_goal"] == 1]
    misses = kicks[kicks["is_goal"] == 0]
    ax.scatter(goals["end_y"], goals["end_z"].clip(upper=config.GOAL_HEIGHT + 0.9),
               c="#2a9d3a", s=60, edgecolors="white", label="Goal", zorder=6)
    ax.scatter(misses["end_y"], misses["end_z"].clip(upper=config.GOAL_HEIGHT + 0.9),
               c="#d62828", marker="X", s=70, edgecolors="white", label="No goal", zorder=6)
    _draw_frame(ax)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    if title:
        ax.set_title(title, fontsize=12)
    fig.tight_layout()
    return fig


def direction_bars(probs: dict[str, float], title: str = "", ax=None):
    """왼쪽/가운데/오른쪽 확률 막대그래프."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 3))
    else:
        fig = ax.figure
    labels = [DIR_LABEL[d] for d in config.DIRECTIONS]
    vals = [probs.get(d, 0) for d in config.DIRECTIONS]
    bars = ax.bar(labels, vals, color=["#457b9d", "#a8a8a8", "#e76f51"])
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.0%}",
                ha="center", va="bottom", fontsize=11)
    ax.set_ylim(0, max(vals + [0.5]) + 0.1)
    ax.set_ylabel("Probability")
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, fontsize=12)
    fig.tight_layout()
    return fig
