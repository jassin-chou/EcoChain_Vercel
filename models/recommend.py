"""
recommend.py — 規則式推薦 + 真實食物網來源（從 train.py 抽出，不依賴 PyTorch）
=============================================================================
main.py 的 /gnn/analyze/detail 會用 rule_recommendation_with_source() 幫每個
推薦物種附上「來自哪個真實食物網、參考文獻、分數增益、Jaccard 相似度」。

原本這些函式放在 train.py，但 train.py 會 import torch，
部署到 Vercel 時改成獨立模組，內容與 train.py 完全相同。
"""

import os
import json
import math

from models.gnn import SPECIES_IDS, SPECIES_IDX, TROPHIC, IS_WATER, IS_TERRAIN

# ══════════════════════════════════════════════════════
# 讀取 real_food_webs.json（由 fetch_mangal.py 產生）
# 若不存在，fallback 到下方手工整理的 6 個食物網
# ══════════════════════════════════════════════════════
_REAL_WEBS_JSON_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "real_food_webs.json")

def _load_real_webs_json() -> list[dict]:
    """載入 fetch_mangal.py 產生的 real_food_webs.json"""
    if not os.path.exists(_REAL_WEBS_JSON_PATH):
        return []
    try:
        with open(_REAL_WEBS_JSON_PATH, encoding="utf-8") as f:
            data = json.load(f)
        webs = data.get("game_webs", [])
        print(f"[Recommend] Loaded {len(webs)} subsets from real_food_webs.json")
        return webs
    except Exception as e:
        print(f"[Recommend] Warning: could not load real_food_webs.json: {e}")
        return []

# ══════════════════════════════════════════════════════
# 真實食物網資料（來源：Mangal 資料庫 / 生態學文獻）
# 每個 set 是一個真實生態系中「共存」的物種子集
# 只保留遊戲中有的物種 ID
# ══════════════════════════════════════════════════════

# Ythan Estuary (Scotland) — 代表性河口食物網
# Huxham et al. 1992 / Mangal network #98
YTHAN_ESTUARY = [
    {"grass", "shrimp", "crab", "duck"},
    {"seaweed", "snail", "crab", "duck"},
    {"grass", "shrimp", "frog", "snake", "bird"},
    {"seaweed", "shrimp", "crab", "salmon"},
    {"grass", "snail", "duck", "crab"},
    {"seaweed", "turtle", "crab", "shrimp"},
]

# Tuesday Lake (Michigan) — 湖泊食物網
# Post et al. 2000 / Mangal network #154
TUESDAY_LAKE = [
    {"grass", "carp", "duck", "frog"},
    {"seaweed", "carp", "shrimp", "frog", "snake"},
    {"lotus", "carp", "shrimp", "duck", "turtle"},
    {"seaweed", "shrimp", "frog", "snake", "bird"},
    {"grass", "rabbit", "frog", "snake"},
    {"lotus", "carp", "turtle", "shrimp"},
]

# Yellowstone grassland — 草原食物網
# Ripple & Beschta 2004 / wolf reintroduction studies
YELLOWSTONE = [
    {"grass", "deer", "wolf", "eagle", "bird"},
    {"grass", "rabbit", "fox", "eagle"},
    {"grass", "deer", "wolf", "bird"},
    {"shrub", "rabbit", "fox", "owl"},
    {"grass", "sheep", "wolf", "eagle"},
    {"grass", "deer", "rabbit", "fox", "wolf"},
    {"shrub", "deer", "wolf", "owl"},
    {"grass", "goat", "wolf", "eagle"},
    {"tree", "deer", "wolf", "owl", "bird"},
]

# Coastal marine — 沿岸食物網
# Based on Patagonian shelf / Mangal network #267
COASTAL_MARINE = [
    {"seaweed", "shrimp", "crab", "salmon", "eagle"},
    {"seaweed", "carp", "salmon", "bird"},
    {"lotus", "shrimp", "turtle", "crab"},
    {"seaweed", "snail", "crab", "salmon"},
    {"grass", "shrimp", "frog", "snake", "bird"},
    {"lotus", "carp", "shrimp", "duck"},
    {"seaweed", "shrimp", "crab", "salmon", "duck"},
]

# Farmland / agricultural — 農地生態系
# Benton et al. 2003 / UK farmland bird studies
FARMLAND = [
    {"wheat", "sheep", "chicken", "fox", "owl"},
    {"grass", "cow", "chicken", "fox", "bird"},
    {"wheat", "rabbit", "fox", "owl", "bird"},
    {"grass", "sheep", "cow", "bee", "butterfly"},
    {"flower", "bee", "butterfly", "bird", "fox"},
    {"wheat", "chicken", "pig", "dog", "fox"},
    {"grass", "rabbit", "sheep", "fox", "eagle"},
    {"berry", "rabbit", "fox", "owl"},
    {"mushroom", "rabbit", "fox", "bird"},
]

# Temperate forest — 溫帶森林
# Białowieża Forest / European Forest Biodiversity studies
TEMPERATE_FOREST = [
    {"tree", "deer", "wolf", "owl", "bird"},
    {"shrub", "rabbit", "fox", "owl"},
    {"tree", "mushroom", "snail", "bird", "fox"},
    {"berry", "deer", "fox", "wolf"},
    {"tree", "bird", "bee", "owl"},
    {"shrub", "deer", "rabbit", "fox", "wolf"},
    {"mushroom", "snail", "bird", "owl"},
    {"tree", "deer", "snake", "eagle"},
    {"berry", "rabbit", "fox", "eagle"},
]

ALL_REAL_WEBS: list[set] = (
    YTHAN_ESTUARY +
    TUESDAY_LAKE +
    YELLOWSTONE +
    COASTAL_MARINE +
    FARMLAND +
    TEMPERATE_FOREST
)

# 過濾掉遊戲裡沒有的物種，並去掉太小的子集
GAME_SPECIES = set(SPECIES_IDS)
_FILTERED_BUILTIN = [
    w for w in (
        {s for s in web if s in GAME_SPECIES}
        for web in ALL_REAL_WEBS
    )
    if len(w) >= 3
]

# ── 嘗試讀取 real_food_webs.json（fetch_mangal.py 的輸出）──────────────
_json_webs = _load_real_webs_json()
if _json_webs:
    # JSON 格式：{"species": [...], "network": "...", "ref": "..."}
    # 轉成 set 供 Jaccard 使用，同時保留 metadata
    REAL_WEBS_FILTERED: list[dict] = []
    for w in _json_webs:
        sp_set = {s for s in w.get("species", []) if s in GAME_SPECIES}
        if len(sp_set) >= 2:
            REAL_WEBS_FILTERED.append({
                "species": sp_set,
                "network": w.get("network", "unknown"),
                "ref":     w.get("ref", ""),
            })
    print(f"[Recommend] Using {len(REAL_WEBS_FILTERED)} real-web subsets from JSON")
else:
    # Fallback：把手工整理的 6 個食物網包成相同格式
    REAL_WEBS_FILTERED = [
        {"species": w, "network": "built-in", "ref": "built-in (models/recommend.py)"}
        for w in _FILTERED_BUILTIN
    ]
    print(f"[Recommend] Using {len(REAL_WEBS_FILTERED)} built-in real-web subsets (run fetch_mangal.py for better data)")


# ══════════════════════════════════════════════════════
# 科學化 eco_score
# ══════════════════════════════════════════════════════

def shannon_diversity(counts: dict) -> float:
    """
    Shannon-Wiener 多樣性指數（Pielou's J evenness）
    H' = -Σ(p_i × ln(p_i))，正規化到 0~1
    """
    total = sum(counts.values())
    if total == 0:
        return 0.0
    h = -sum(
        (n / total) * math.log(n / total)
        for n in counts.values() if n > 0
    )
    h_max = math.log(max(len(counts), 1))
    return h / h_max if h_max > 0 else 0.0


def trophic_completeness(counts: dict) -> float:
    """
    營養層完整性（0~1）：
      +1/3 有生產者，+1/3 有初級消費者，+1/3 有高階消費者
    斷鏈懲罰：草食無植物 −0.25，掠食無獵物 −0.25
    """
    has_producer  = any(
        TROPHIC.get(s, 0) == 0 and s not in IS_TERRAIN
        for s in counts
    )
    has_herbivore = any(TROPHIC.get(s, 0) == 1   for s in counts)
    has_omnivore  = any(TROPHIC.get(s, 0) == 1.5 for s in counts)
    has_predator  = any(TROPHIC.get(s, 0) >= 2   for s in counts)

    score = (
        (1/3 if has_producer else 0) +
        (1/3 if (has_herbivore or has_omnivore) else 0) +
        (1/3 if has_predator else 0)
    )
    if (has_herbivore or has_omnivore) and not has_producer:
        score -= 0.25   # 草食動物沒有植物
    if has_predator and not has_herbivore and not has_omnivore:
        score -= 0.25   # 掠食者沒有獵物

    return max(0.0, min(1.0, score))


def aquatic_bonus(counts: dict) -> float:
    """水域生態：有水體 + 水生動物 → +0.1，有水生動物但無水體 → −0.1"""
    has_water   = "pond" in counts or "stream" in counts
    has_aquatic = any(
        s in IS_WATER and TROPHIC.get(s, 0) > 0
        for s in counts
    )
    if has_water and has_aquatic:
        return 0.1
    if has_aquatic and not has_water:
        return -0.1
    return 0.0


def pollinator_bonus(counts: dict) -> float:
    """授粉者（蜜蜂/蝴蝶）+ 有植物 → +0.05"""
    has_plants    = any(
        TROPHIC.get(s, 0) == 0 and s not in IS_TERRAIN
        for s in counts
    )
    has_pollinator = "bee" in counts or "butterfly" in counts
    return 0.05 if (has_plants and has_pollinator) else 0.0


def infrastructure_bonus(counts: dict) -> float:
    """人工設施加分（上限 0.10）"""
    bonus = (
        0.03 * ("compost"   in counts) +
        0.03 * ("birdhouse" in counts) +
        0.02 * ("rockpile"  in counts) +
        0.02 * ("fence"     in counts)
    )
    return min(bonus, 0.10)


def eco_score(species_counts: dict) -> float:
    """
    最終生態分數 0~100：
      25% Shannon 多樣性（Pielou's J evenness）
      60% 營養層完整性（最重要：有沒有完整食物鏈）
      15% 水域生態 + 授粉者 + 基礎設施

    設計依據：
    - 單一植物 → ~38，植物+草食 → ~68，完整三層 → ~81
    - 加水域、授粉者、設施後可達 ~90
    - 斷鏈（草食無植物、掠食無獵物）大幅扣分

    raw 理論最大值 = 0.25 + 0.60 + 0.35 + 0.10 + 0.05 + 0.10 = 1.45
    """
    if not species_counts:
        return 10.0

    H = shannon_diversity(species_counts)
    T = trophic_completeness(species_counts)
    A = aquatic_bonus(species_counts)
    P = pollinator_bonus(species_counts)
    I = infrastructure_bonus(species_counts)

    raw   = H * 0.25 + T * 0.60 + 0.35 + A + P + I
    score = raw / 1.45 * 100
    return round(max(5.0, min(100.0, score)), 1)


# 向後相容別名（main.py 不需改動）
def rule_score(species_counts: dict) -> float:
    return eco_score(species_counts)


# ══════════════════════════════════════════════════════
# 推薦系統（分數增益 × 60% + 真實食物網相符性 × 40%）
# ══════════════════════════════════════════════════════

def _real_web_affinity(species: str, present: set) -> tuple[float, str, str]:
    """
    計算「加入此物種」與真實食物網的最大 Jaccard 相似度。
    回傳 (score, network_name, reference)。
    分數越高 → 越符合真實存在的生態組合。
    """
    best_score = 0.0
    best_network = ""
    best_ref = ""
    for entry in REAL_WEBS_FILTERED:
        web  = entry["species"] if isinstance(entry, dict) else entry
        name = entry.get("network", "") if isinstance(entry, dict) else ""
        ref  = entry.get("ref", "")    if isinstance(entry, dict) else ""
        if species not in web:
            continue
        intersection = len(present & web)
        union        = len(present | web)
        score        = intersection / union if union > 0 else 0.0
        if score > best_score:
            best_score   = score
            best_network = name
            best_ref     = ref
    return best_score, best_network, best_ref


def rule_recommendation(species_counts: dict) -> list[int]:
    """
    綜合推薦，回傳 top-5 物種 index：
      30% 分數增益（eco_score 公式）   ← v3: 從 60% 降到 30%
      70% 真實食物網 Jaccard 相符性   ← v3: 從 40% 升到 70%

    降低公式權重，讓推薦更貼近「真實生態系中實際共存的組合」。
    """
    present = set(species_counts.keys())
    base    = eco_score(species_counts)

    gains = []
    for s in SPECIES_IDS:
        if s in present:
            continue
        trial = dict(species_counts)
        trial[s] = 1
        score_gain, _, _ = (eco_score(trial) - base), "", ""
        score_gain       = eco_score(trial) - base          # -30~+30
        web_affinity, _, _ = _real_web_affinity(s, present) # 0~1

        # v3: 30% 分數增益 + 70% Jaccard
        combined = score_gain / 30 * 0.30 + web_affinity * 0.70
        gains.append((combined, SPECIES_IDX[s]))

    gains.sort(reverse=True)
    return [idx for _, idx in gains[:5]]


def rule_recommendation_with_source(species_counts: dict) -> list[dict]:
    """
    同 rule_recommendation，但回傳完整 metadata 供前端顯示來源。
    回傳格式：
      [{"id": "fox", "idx": 23, "network": "Yellowstone", "ref": "Ripple & Beschta 2004",
        "score_gain": 8.2, "jaccard": 0.42, "combined": 0.37}, ...]
    """
    present = set(species_counts.keys())
    base    = eco_score(species_counts)

    gains = []
    for s in SPECIES_IDS:
        if s in present:
            continue
        trial = dict(species_counts)
        trial[s] = 1
        sg             = eco_score(trial) - base
        jacc, net, ref = _real_web_affinity(s, present)
        combined       = sg / 30 * 0.30 + jacc * 0.70
        gains.append({
            "id":         s,
            "idx":        SPECIES_IDX[s],
            "score_gain": round(sg, 2),
            "jaccard":    round(jacc, 3),
            "combined":   combined,
            "network":    net,
            "ref":        ref,
        })

    gains.sort(key=lambda x: x["combined"], reverse=True)
    return gains[:5]
