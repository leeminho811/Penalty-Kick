"""데이터 살펴보기 (EDA: Exploratory Data Analysis).

사용법:
    python -m src.eda

숫자 요약은 화면에 출력하고, 그래프는 outputs/ 폴더에 저장한다.
발표 자료에 쓸 그림을 여기서 만들면 된다.
"""
import matplotlib.pyplot as plt
import pandas as pd

from src import config
from src.features import load_penalties
from src.viz import goal_heatmap, shot_map


def main():
    df = load_penalties()
    config.OUTPUTS_DIR.mkdir(exist_ok=True)

    print(f"페널티킥 {len(df)}개 · 선수 {df.player_id.nunique()}명 · "
          f"경기 {df.match_id.nunique()}개 · {df.match_date.min():%Y}~{df.match_date.max():%Y}")
    print(f"전체 성공률 {df.is_goal.mean():.1%}")

    print("\n[결과 종류]")
    print(df["outcome"].value_counts().to_string())

    print("\n[정규시간 vs 승부차기 성공률]")
    print(df.groupby("is_shootout")["is_goal"].agg(["count", "mean"])
            .rename(index={0: "정규/연장", 1: "승부차기"})
            .to_string(formatters={"mean": "{:.1%}".format}))

    print("\n[주발별 방향 비율] ← 자연스러운 방향으로 많이 차는지 확인")
    by_foot = pd.crosstab(df["foot"], df["direction"], normalize="index")[config.DIRECTIONS]
    print(by_foot.to_string(float_format="{:.0%}".format))

    print("\n[방향별 성공률]")
    print(df.groupby("direction")["is_goal"].agg(["count", "mean"])
            .reindex(config.DIRECTIONS).to_string(formatters={"mean": "{:.1%}".format}))

    print("\n[자연스러운 방향 vs 반대 방향 성공률] (가운데 제외)")
    side = df[df["direction"] != "center"]
    print(side.groupby("is_natural")["is_goal"].agg(["count", "mean"])
              .rename(index={0: "반대 방향", 1: "자연스러운 방향"})
              .to_string(formatters={"mean": "{:.1%}".format}))

    print("\n[같은 선수가 연속으로 찰 때 직전과 같은 방향으로 찬 비율]")
    repeat = df[df["prev_direction"] != "none"]
    print(f"  {(repeat['direction'] == repeat['prev_direction']).mean():.0%} "
          f"({len(repeat)}개 킥 기준)")

    print("\n[킥 수가 많은 선수 TOP 10]")
    top = (df.groupby("player")
             .agg(kicks=("is_goal", "size"), success=("is_goal", "mean"),
                  left=("direction", lambda s: (s == "left").mean()),
                  center=("direction", lambda s: (s == "center").mean()),
                  right=("direction", lambda s: (s == "right").mean()))
             .sort_values("kicks", ascending=False).head(10))
    print(top.to_string(formatters={c: "{:.0%}".format
                                    for c in ["success", "left", "center", "right"]}))

    # ── 그림 저장 ──
    figs = {
        "eda_all_kicks.png": shot_map(df, title=f"All penalties ({len(df)})"),
        "eda_zone_success.png": goal_heatmap(
            df.groupby("zone")["is_goal"].mean().to_dict(),
            title="Actual success rate by zone"),
        "eda_zone_share.png": goal_heatmap(
            df["zone"].value_counts(normalize=True).to_dict(),
            title="Where are penalties kicked? (share of kicks)",
            cmap="Blues", vmin=0, vmax=0.4),
    }
    fig, ax = plt.subplots(figsize=(6, 3.5))
    by_foot.rename(columns=str.title).plot.bar(ax=ax, rot=0,
                                                color=["#457b9d", "#a8a8a8", "#e76f51"])
    ax.set_title("Direction by kicking foot (kicker's view)")
    ax.set_ylabel("Share")
    ax.set_xlabel("")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    figs["eda_direction_by_foot.png"] = fig

    for name, fig in figs.items():
        fig.savefig(config.OUTPUTS_DIR / name, dpi=120)
        plt.close(fig)
    print(f"\n그림 {len(figs)}개 저장: {config.OUTPUTS_DIR}/")


if __name__ == "__main__":
    main()
