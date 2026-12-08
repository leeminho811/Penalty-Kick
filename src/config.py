"""프로젝트 전체에서 같이 쓰는 설정값 모음."""
from pathlib import Path

# ── 폴더 경로 ───────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"          # 경기별 다운로드 결과 (이어받기용)
PENALTIES_CSV = DATA_DIR / "penalties.csv"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

# ── StatsBomb 오픈 데이터 ─────────────────────────────────────
STATSBOMB_BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"

# ── 골대 좌표 (StatsBomb 좌표계, 단위: 야드) ──────────────────
# 공격 방향은 항상 x=120 쪽. 키커가 골대를 바라볼 때
# y가 작을수록 키커 기준 "왼쪽", 클수록 "오른쪽"이다.
GOAL_LEFT_POST_Y = 36.0
GOAL_RIGHT_POST_Y = 44.0
GOAL_WIDTH = GOAL_RIGHT_POST_Y - GOAL_LEFT_POST_Y   # 8야드 (7.32m)
GOAL_HEIGHT = 2.67                                   # 8피트 (2.44m)

# 골대를 가로로 3등분해서 방향을 정한다.
LEFT_EDGE = GOAL_LEFT_POST_Y + GOAL_WIDTH / 3        # 38.67
RIGHT_EDGE = GOAL_RIGHT_POST_Y - GOAL_WIDTH / 3      # 41.33
# 세로는 절반 기준으로 위/아래
HIGH_LOW_EDGE = GOAL_HEIGHT / 2

# ── 라벨 ────────────────────────────────────────────────────
DIRECTIONS = ["left", "center", "right"]
HEIGHTS = ["high", "low"]
ZONES = [f"{d}_{h}" for h in HEIGHTS for d in DIRECTIONS]  # 6구역

DIRECTION_KO = {"left": "왼쪽", "center": "가운데", "right": "오른쪽"}
HEIGHT_KO = {"high": "위", "low": "아래"}


def zone_ko(zone: str) -> str:
    """'left_low' -> '왼쪽 아래'"""
    d, h = zone.split("_")
    return f"{DIRECTION_KO[d]} {HEIGHT_KO[h]}"


# ── 다운로드할 대회 묶음 (competition_id, season_id) ────────────
# small: 최근 국제대회만 (빠르게 테스트할 때)
PRESET_SMALL = [
    (43, 106),   # FIFA World Cup 2022
    (43, 3),     # FIFA World Cup 2018
    (55, 282),   # UEFA Euro 2024
    (55, 43),    # UEFA Euro 2020
    (223, 282),  # Copa America 2024
    (1267, 107), # African Cup of Nations 2023
]
# men / women / all 은 competitions.json 을 읽어서 성별로 자동 선택한다.
PRESETS = ["small", "men", "women", "all"]
