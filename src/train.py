"""모델 학습 + 평가.

사용법:
    python -m src.train

두 개의 모델을 만든다.
  1) 방향 모델 (골키퍼 입장): 이 키커는 왼쪽/가운데/오른쪽 중 어디로 찰까?
  2) 득점 모델 (키커 입장):   이 구역으로 차면 골이 될 확률은?

평가 방법: 5겹 교차검증 (같은 경기의 킥은 같은 묶음에 넣음)
  - 데이터가 1000개 정도로 적어서, 한 번만 나눠 시험하면 운에 따라 결과가 크게 흔들린다.
    5번 나눠서 평균을 내면 더 믿을 만하다.
  - '최근 20%를 시험용' 으로 자르면 시험 데이터가 대부분 국제대회 승부차기라서
    학습 데이터(대부분 리그 경기)와 성격이 너무 달라진다.
  - 선수 과거 기록 특징은 처음부터 '그 킥 이전 기록'만 쓰도록 만들었기 때문에
    섞어서 나눠도 정답이 새어 들어가지 않는다.
"""
from __future__ import annotations

import json
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             log_loss, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.features import (DIRECTION_FEATURES, GOAL_FEATURES, load_penalties,
                          make_direction_X, make_goal_X, zone_candidates)

RANDOM_STATE = 42
N_SPLITS = 5


def make_cv():
    return StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


def habit_baseline(df: pd.DataFrame) -> np.ndarray:
    """규칙: 그 선수가 지금까지 제일 많이 찬 방향 (기록이 없으면 주발의 자연스러운 방향)."""
    rates = df[[f"prior_{d}_rate" for d in config.DIRECTIONS]].to_numpy()
    habit = np.array(config.DIRECTIONS)[rates.argmax(axis=1)]
    return np.where(df["prior_n"] > 0, habit, df["natural_side"])


def direction_candidates() -> dict:
    """비교할 머신러닝 모델들. 여기에 모델을 추가해서 실험해 보자."""
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=15,
            random_state=RANDOM_STATE),
    }


def summarize(scores: dict) -> dict:
    """폴드별 점수 리스트 → 평균, 표준편차."""
    out = {}
    for name, metrics in scores.items():
        out[name] = {}
        for metric, vals in metrics.items():
            if vals:
                out[name][metric] = float(np.mean(vals))
                out[name][metric + "_std"] = float(np.std(vals))
    return out


def cv_feature_importance(df: pd.DataFrame, model_name: str) -> pd.Series:
    """특징 하나를 무작위로 섞었을 때 검증 성능(log loss)이 얼마나 나빠지는지.

    많이 나빠질수록 중요한 특징. 0 근처나 음수면 별 도움이 안 되는 특징이다.
    (학습에 안 쓴 검증 폴드에서 재야 과대평가가 없다)
    """
    imps = []
    for tr_idx, te_idx in make_cv().split(df, df["direction"], groups=df["match_id"]):
        train, test = df.iloc[tr_idx], df.iloc[te_idx]
        model = direction_candidates()[model_name].fit(make_direction_X(train), train["direction"])
        r = permutation_importance(model, make_direction_X(test), test["direction"],
                                   scoring="neg_log_loss", n_repeats=5,
                                   random_state=RANDOM_STATE)
        imps.append(r.importances_mean)
    return pd.Series(np.mean(imps, axis=0), index=DIRECTION_FEATURES).sort_values(ascending=False)


# ── 1. 방향 모델 ────────────────────────────────────────────────


def train_direction_model(df: pd.DataFrame) -> dict:
    print("\n" + "=" * 62)
    print("1) 방향 모델: 키커가 어디로 찰까? (left / center / right)")
    print("=" * 62)
    print("전체 정답 분포:", ", ".join(
        f"{d} {(df.direction == d).mean():.0%}" for d in config.DIRECTIONS))

    scores = defaultdict(lambda: {"accuracy": [], "log_loss": []})
    oof_pred = {name: pd.Series(index=df.index, dtype=object) for name in direction_candidates()}

    for tr_idx, te_idx in make_cv().split(df, df["direction"], groups=df["match_id"]):
        train, test = df.iloc[tr_idx], df.iloc[te_idx]
        X_tr, y_tr = make_direction_X(train), train["direction"]
        X_te, y_te = make_direction_X(test), test["direction"]

        # 기준선(baseline): 머신러닝이 이것보다 잘해야 의미가 있다
        dummy = DummyClassifier(strategy="prior").fit(X_tr, y_tr)
        scores["baseline_majority"]["accuracy"].append(accuracy_score(y_te, dummy.predict(X_te)))
        scores["baseline_majority"]["log_loss"].append(
            log_loss(y_te, dummy.predict_proba(X_te), labels=dummy.classes_))
        scores["rule_natural_side"]["accuracy"].append(accuracy_score(y_te, test["natural_side"]))
        scores["rule_player_habit"]["accuracy"].append(accuracy_score(y_te, habit_baseline(test)))

        for name, model in direction_candidates().items():
            model.fit(X_tr, y_tr)
            pred = model.predict(X_te)
            oof_pred[name].iloc[te_idx] = pred
            scores[name]["accuracy"].append(accuracy_score(y_te, pred))
            scores[name]["log_loss"].append(
                log_loss(y_te, model.predict_proba(X_te), labels=model.classes_))

    results = summarize(scores)
    print(f"\n{N_SPLITS}겹 교차검증 결과 (평균 ± 표준편차)")
    print("  모델                  정확도           log loss (낮을수록 좋음)")
    for name, r in results.items():
        acc = f"{r['accuracy']:.1%} ± {r['accuracy_std']:.1%}"
        ll = f"{r['log_loss']:.3f}" if "log_loss" in r else "  -"
        print(f"  {name:<21} {acc:<16} {ll}")
    print("  (무작위로 찍으면 정확도 33%, log loss 1.099)")

    best_name = min(direction_candidates(), key=lambda n: results[n]["log_loss"])
    print(f"\n선택된 모델 (log loss 기준): {best_name}")

    cm = confusion_matrix(df["direction"], oof_pred[best_name], labels=config.DIRECTIONS)
    print("\n혼동행렬 (행=실제, 열=예측):")
    print(pd.DataFrame(cm, index=[f"실제 {d}" for d in config.DIRECTIONS],
                       columns=[f"예측 {d}" for d in config.DIRECTIONS]).to_string())

    importance = cv_feature_importance(df, best_name)
    print("\n특징 중요도 (섞으면 log loss가 얼마나 나빠지나, 클수록 중요):")
    for feat, val in importance.items():
        print(f"  {feat:<22} {val:+.4f}")

    # 최종 모델은 전체 데이터로 다시 학습해서 저장 (앱/예측에서 사용)
    final = direction_candidates()[best_name].fit(make_direction_X(df), df["direction"])
    joblib.dump({"model": final, "name": best_name, "features": DIRECTION_FEATURES},
                config.MODELS_DIR / "direction_model.joblib")
    return {"best_model": best_name, "cv": results,
            "feature_importance": importance.round(4).to_dict()}


# ── 2. 득점 모델 ────────────────────────────────────────────────


def goal_candidate():
    return LogisticRegression(C=0.5, max_iter=2000)


def train_goal_model(df: pd.DataFrame) -> dict:
    print("\n" + "=" * 62)
    print("2) 득점 모델: 이 구역으로 차면 골이 될 확률은?")
    print("=" * 62)

    zone_table = (df.groupby("zone")["is_goal"].agg(["count", "mean"])
                  .reindex(config.ZONES).rename(columns={"count": "킥 수", "mean": "성공률"}))
    print("구역별 실제 성공률:")
    print(zone_table.to_string(formatters={"성공률": "{:.0%}".format}))

    scores = defaultdict(lambda: {"log_loss": [], "brier": [], "auc": []})
    for tr_idx, te_idx in make_cv().split(df, df["is_goal"], groups=df["match_id"]):
        train, test = df.iloc[tr_idx], df.iloc[te_idx]
        y_te = test["is_goal"]

        base_p = np.full(len(test), train["is_goal"].mean())   # 기준선: 평균 성공률
        model = goal_candidate().fit(make_goal_X(train), train["is_goal"])
        p = model.predict_proba(make_goal_X(test))[:, 1]
        for name, prob in [("baseline_constant", base_p), ("logistic_regression", p)]:
            scores[name]["log_loss"].append(log_loss(y_te, prob, labels=[0, 1]))
            scores[name]["brier"].append(brier_score_loss(y_te, prob))
            scores[name]["auc"].append(0.5 if name == "baseline_constant"
                                       else roc_auc_score(y_te, prob))

    results = summarize(scores)
    print(f"\n{N_SPLITS}겹 교차검증 결과")
    print("  모델                  log loss   Brier    AUC")
    for name, r in results.items():
        print(f"  {name:<21} {r['log_loss']:.3f}      {r['brier']:.3f}    {r['auc']:.3f}")
    print("  (AUC 0.5 = 찍기 수준, 1.0 = 완벽)")

    final = goal_candidate().fit(make_goal_X(df), df["is_goal"])
    print("\n계수 (+ 면 골 확률을 올림, - 면 내림):")
    for name, coef in zip(GOAL_FEATURES, final.coef_[0]):
        print(f"  {name:<18} {coef:+.3f}")

    print("\n예시) 오른발잡이가 정규시간에 찰 때 구역별 예상 성공률:")
    cand = zone_candidates("Right Foot", is_shootout=False)
    probs = final.predict_proba(make_goal_X(cand))[:, 1]
    for zone, prob in sorted(zip(cand["zone"], probs), key=lambda t: -t[1]):
        print(f"  {config.zone_ko(zone):<8} {prob:.0%}")

    joblib.dump({"model": final, "name": "logistic_regression", "features": GOAL_FEATURES},
                config.MODELS_DIR / "goal_model.joblib")
    return {"cv": results}


def main():
    df = load_penalties()
    print(f"페널티킥 {len(df)}개, 선수 {df.player_id.nunique()}명, "
          f"경기 {df.match_id.nunique()}개, 전체 성공률 {df.is_goal.mean():.0%}")
    config.MODELS_DIR.mkdir(exist_ok=True)

    metrics = {
        "n_kicks": len(df),
        "direction": train_direction_model(df),
        "goal": train_goal_model(df),
    }
    (config.MODELS_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n모델 저장 완료: {config.MODELS_DIR}/")


if __name__ == "__main__":
    main()
