"""StatsBomb 오픈 데이터에서 페널티킥만 뽑아 data/penalties.csv 로 저장한다.

사용법 (프로젝트 폴더에서):
    python -m src.load_data                 # 남자 대회 전체 (처음엔 몇 분)
    python -m src.load_data --preset small  # 최근 국제대회만 (1~2분)

경기마다 이벤트 파일(3~4MB)을 받아서 페널티킥만 남기고 버린다.
결과는 data/cache/ 에 경기별로 저장되므로, 중간에 끊겨도 다시 실행하면 이어서 받는다.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

from src import config

SESSION = requests.Session()


def fetch_json(path: str, retries: int = 4):
    """StatsBomb 저장소에서 JSON 하나를 받아온다. 네트워크 오류면 몇 번 재시도."""
    url = f"{config.STATSBOMB_BASE}/{path}"
    for attempt in range(retries):
        try:
            resp = SESSION.get(url, timeout=60)
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError):
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def select_competitions(preset: str) -> list[tuple[int, int]]:
    """preset 이름에 맞는 (competition_id, season_id) 목록을 만든다."""
    if preset == "small":
        return list(config.PRESET_SMALL)
    comps = fetch_json("competitions.json")
    genders = {"men": {"male"}, "women": {"female"}, "all": {"male", "female"}}[preset]
    return [
        (c["competition_id"], c["season_id"])
        for c in comps
        if c["competition_gender"] in genders
    ]


def extract_penalties(events: list[dict], match: dict) -> list[dict]:
    """한 경기의 이벤트 목록에서 페널티킥 슛만 골라 한 줄씩 정리한다.

    킥 '직전'의 스코어도 같이 기록한다 (모델 입력으로 쓰려고).
    """
    # 팀 이름은 이벤트 안의 선발 명단(Starting XI)에서 가져온다.
    # (경기 정보와 이벤트의 팀 이름 표기가 다른 경기가 가끔 있음)
    teams = [e["team"]["name"] for e in events if e["type"]["name"] == "Starting XI"]
    if len(teams) != 2:
        teams = [match["home_team"]["home_team_name"], match["away_team"]["away_team_name"]]
    by_id = {e["id"]: e for e in events}

    goals = defaultdict(int)            # 정규/연장 스코어
    shootout_goals = defaultdict(int)   # 승부차기 스코어
    shootout_kicks = defaultdict(int)   # 팀별 승부차기 순번
    rows = []

    for e in sorted(events, key=lambda e: e["index"]):
        etype = e["type"]["name"]
        team = e["team"]["name"]

        if etype == "Own Goal For":
            goals[team] += 1
            continue
        if etype != "Shot":
            continue

        shot = e["shot"]
        is_goal = shot["outcome"]["name"] == "Goal"
        period = e["period"]

        if shot["type"]["name"] == "Penalty":
            opponent = teams[1] if team == teams[0] else teams[0]
            is_shootout = period == 5
            if is_shootout:
                shootout_kicks[team] += 1

            # 키커가 찬 직후의 골키퍼 이벤트에서 골키퍼 이름을 찾는다.
            keeper = None
            for rid in e.get("related_events", []):
                rel = by_id.get(rid)
                if rel and rel["type"]["name"] == "Goal Keeper":
                    keeper = rel["player"]["name"]
                    break

            end = shot.get("end_location") or [None, None, None]
            rows.append({
                "match_id": match["match_id"],
                "match_date": match["match_date"],
                "kick_off": match.get("kick_off") or "",
                "event_index": e["index"],
                "competition": match["competition"]["competition_name"],
                "season": match["season"]["season_name"],
                "team": team,
                "opponent": opponent,
                "player_id": e["player"]["id"],
                "player": e["player"]["name"],
                "keeper": keeper,
                "period": period,
                "minute": e["minute"],
                "is_shootout": int(is_shootout),
                "shootout_kick_no": shootout_kicks[team] if is_shootout else 0,
                "score_diff": goals[team] - goals[opponent],
                "shootout_score_diff": (
                    shootout_goals[team] - shootout_goals[opponent] if is_shootout else 0
                ),
                "foot": shot.get("body_part", {}).get("name"),
                "end_x": end[0],
                "end_y": end[1] if len(end) > 1 else None,
                "end_z": end[2] if len(end) > 2 else None,
                "outcome": shot["outcome"]["name"],
                "is_goal": int(is_goal),
                "statsbomb_xg": shot.get("statsbomb_xg"),
            })

        # 스코어 갱신은 기록한 '다음'에 한다 (킥 직전 스코어를 남기기 위해)
        if is_goal:
            if period == 5:
                shootout_goals[team] += 1
            else:
                goals[team] += 1

    return rows


def process_match(match: dict) -> list[dict]:
    """경기 하나 처리. 캐시가 있으면 다운로드 없이 캐시를 읽는다."""
    cache_file = config.CACHE_DIR / f"{match['match_id']}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    events = fetch_json(f"events/{match['match_id']}.json")
    rows = extract_penalties(events, match)
    cache_file.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return rows


def main():
    parser = argparse.ArgumentParser(description="StatsBomb 페널티킥 데이터 수집")
    parser.add_argument("--preset", choices=config.PRESETS, default="men",
                        help="받을 대회 묶음 (기본: men)")
    parser.add_argument("--workers", type=int, default=16, help="동시에 받을 개수")
    args = parser.parse_args()

    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)

    comps = select_competitions(args.preset)
    print(f"대회/시즌 {len(comps)}개에서 경기 목록을 가져오는 중...")
    matches = []
    for comp_id, season_id in comps:
        matches.extend(fetch_json(f"matches/{comp_id}/{season_id}.json"))
    print(f"경기 {len(matches)}개 처리 시작 (이미 받은 경기는 건너뜀)")

    rows, failed = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_match, m): m for m in matches}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                rows.extend(fut.result())
            except Exception as exc:  # 한 경기 실패해도 나머지는 계속
                failed.append((futures[fut]["match_id"], exc))
            if i % 100 == 0 or i == len(matches):
                print(f"  {i}/{len(matches)} 경기, 페널티킥 {len(rows)}개")

    if failed:
        print(f"경고: {len(failed)}경기 실패 (다시 실행하면 그 경기만 다시 받음)")
        for mid, exc in failed[:5]:
            print(f"  match {mid}: {exc}")

    df = pd.DataFrame(rows).drop_duplicates(subset=["match_id", "event_index"])
    df = df.sort_values(["match_date", "kick_off", "match_id", "event_index"])
    df = df.reset_index(drop=True)
    config.DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(config.PENALTIES_CSV, index=False)
    print(f"저장 완료: {config.PENALTIES_CSV} ({len(df)}개)")


if __name__ == "__main__":
    main()
