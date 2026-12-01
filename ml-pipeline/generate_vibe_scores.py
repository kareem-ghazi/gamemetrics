#!/usr/bin/env python3
"""
Leak-Free Pre-Release Vibe Score Generator (hype_score, story_score, nostalgia_score).

Scores every game strictly from pre-release LLM-observable concept inputs:
  - name / title
  - genres
  - clean_description (or short_description / description fallback)

Design Fixes vs Legacy Implementation:
  1. Zero Post-Launch Target Leakage: Removed approval_rate, owners, and average_playtime
     which leaked the target is_hit label and caused catastrophic deployment drift when
     real LLM predictions replaced offline CSV vibe scores.
  2. Zero Hidden-Variable Noise: Removed release_year (+4.5 nostalgia bias), publisher,
     and unprompted categories/tags so 100% of ground-truth variation is observable inside
     the prompt given to Qwen/Qwen3.5-0.8B during Phase 3 LoRA fine-tuning and Phase 4 /predict.
  3. Accurate Boundary-Aware Matching: Replaced raw substring checks (e.g., "2d", "rpg",
     broken OWNERS_HYPE_WEIGHTS spacing) with precompiled word-boundary regex extractors
     and shared delimited token parsing.
"""

import re
from typing import Dict, Any, Pattern, Set, Union

import numpy as np
import pandas as pd

from config import parse_delimited_tokens


def _compile_keyword_pattern(words: tuple[str, ...]) -> Pattern[str]:
    """Compiles a case-insensitive alphanumeric boundary regex for multi-word phrases."""
    escaped = sorted((re.escape(w) for w in words), key=len, reverse=True)
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(escaped) + r")(?![a-z0-9])", re.IGNORECASE)


def _count_unique_matches(pattern: Pattern[str], text: str, cap: int) -> int:
    """Counts distinct matched phrases in text, capped to keep weights well-calibrated."""
    if not text:
        return 0
    return min(cap, len({m.group(0).lower() for m in pattern.finditer(text)}))


# ---------------------------------------------------------------------------
# Precompiled Semantic Concept Extractors (100% Pre-Release Observable)
# ---------------------------------------------------------------------------

# Hype cues: kinetic hooks, replayability, co-op/creative charm vs live-service/MMO drag
_RX_HYPE_SURGE = _compile_keyword_pattern((
    "roguelike", "roguelite", "deckbuilder", "co-op", "cooperative", "local co-op",
    "open world", "sandbox", "procedural", "mod support", "workshop", "boss", "bosses",
    "bullet hell", "touhou", "metroidvania", "automation", "colony", "fast-paced",
    "fast paced", "adrenaline", "explosive", "intense", "rhythm", "soulslike",
    "physics", "action-packed", "replayability", "endless", "survivor",
))

_RX_HYPE_CRAFT = _compile_keyword_pattern((
    "cute", "cozy", "relaxing", "charming", "hilarious", "wholesome", "cat", "cats",
    "hand-crafted", "handcrafted", "hand-drawn", "satisfying", "tactical", "turn-based",
    "build", "craft", "crafting", "upgrade", "upgrades", "customize", "customizable",
    "puzzle", "puzzles", "unique", "master", "challenge", "challenging", "style",
    "stylish", "humor", "comedy", "fun", "dynamic",
))

_RX_HYPE_DRAG = _compile_keyword_pattern((
    "massively multiplayer", "mmorpg", "mmo", "microtransaction", "free to play",
    "early access", "mahjong", "solitaire", "hidden object", "vr only",
    "multiplayer only", "online pvp", "pay to win", "simple game", "basic",
))

# Story cues: narrative framing, lore depth, mystery vs pure mechanical/abstract games
_RX_STORY_DEEP = _compile_keyword_pattern((
    "story", "story-driven", "narrative", "lore", "plot", "dialogue", "branching",
    "choices", "choices matter", "multiple endings", "interactive fiction",
    "visual novel", "protagonist", "companion", "companions", "chapter", "chapters",
    "chronicles", "tale", "tales", "voicing", "voiced",
))

_RX_STORY_WORLD = _compile_keyword_pattern((
    "character", "characters", "world", "universe", "kingdom", "realm", "empire",
    "ancient", "mystery", "secrets", "detective", "investigation", "conspiracy",
    "journey", "odyssey", "legend", "myth", "memory", "memories", "emotional",
    "comedy", "satire", "gothic", "horror", "psychological", "cyberpunk", "fantasy",
    "quest", "quests", "adventure", "discover", "uncover", "campaign", "hero",
    "survive", "escape", "dark", "epic",
))

_RX_STORY_MINIMAL = _compile_keyword_pattern((
    "simulator", "tycoon", "arcade", "benchmark", "utility", "racing", "soccer",
    "football", "basketball", "tennis", "golf", "mahjong", "solitaire", "chess",
    "vr experience", "sandbox", "match-3", "clicker",
))

# Nostalgia cues: retro visuals/audio, classic arcade/golden-age genres vs modern hardware pitch
_RX_NOST_VISUAL = _compile_keyword_pattern((
    "pixel", "pixel art", "pixels", "pixelated", "8-bit", "16-bit", "32-bit",
    "chiptune", "synthwave", "crt", "low-poly", "low poly", "ps1", "retro", "voxel",
    "ascii", "2d", "sprite", "sprites", "hand-drawn", "bit",
))

_RX_NOST_GENRE = _compile_keyword_pattern((
    "metroidvania", "platformer", "arcade", "shoot 'em up", "shmup", "beat 'em up",
    "side-scroller", "side scroller", "point-and-click", "point & click", "turn-based",
    "crpg", "jrpg", "dungeon crawler", "isometric", "top-down", "twin-stick",
    "bullet hell", "arena", "roguelike", "scrolling", "puzzle", "board", "card",
))

_RX_NOST_HERITAGE = _compile_keyword_pattern((
    "classic", "classics", "old-school", "old school", "throwback", "90s", "80s",
    "remastered", "remake", "definitive edition", "hd", "dx", "collection",
    "anthology", "tribute", "homage", "golden age", "inspired by", "nostalgic",
    "traditional", "vintage", "original", "sequel",
))

_RX_NOST_MODERN = _compile_keyword_pattern((
    "vr", "virtual reality", "unreal engine", "ray tracing", "esports",
    "battle royale", "realistic", "photorealistic", "modern warfare", "live service",
))

_RX_SEQUEL_EDITION = re.compile(
    r"\b(?:2|3|4|ii|iii|iv|hd|dx|remastered|definitive)\b", re.IGNORECASE
)


def _clamp_score(value: float) -> float:
    return round(float(max(1.0, min(10.0, value))), 1)


def _extract_pitch_craft_signal(title: str, desc: str, n_genres: int) -> tuple[float, bool, bool, int]:
    """Computes observable pitch clarity, sequel cues, subtitle structure, and exclamation count."""
    words = desc.split()
    n_words = len(words)
    upper_ratio = sum(1 for c in desc if c.isupper()) / max(len(desc), 1)
    excl_count = desc.count("!")
    has_sequel = bool(_RX_SEQUEL_EDITION.search(title))
    has_subtitle = ":" in title or " - " in title

    pitch_q = 0.0
    if 15 <= n_words <= 70:
        pitch_q += 0.55
    elif n_words >= 8:
        pitch_q += 0.25
    else:
        pitch_q -= 0.55

    if n_genres > 4:
        pitch_q -= 0.45
    elif 1 <= n_genres <= 3:
        pitch_q += 0.30

    if upper_ratio > 0.14 or excl_count >= 4:
        pitch_q -= 0.50
    if '"' in desc:
        pitch_q += 0.30

    return pitch_q, has_sequel, has_subtitle, excl_count


def _score_hype(
    g_tokens: Set[str], text: str, pitch_q: float, has_sequel: bool, excl_count: int
) -> float:
    hype = 4.4 + pitch_q
    if "indie" in g_tokens:
        hype += 0.60
    if "action" in g_tokens:
        hype += 0.50
    if "casual" in g_tokens:
        hype += 0.40
    if "adventure" in g_tokens:
        hype += 0.35
    if "rpg" in g_tokens:
        hype += 0.30
    if "simulation" in g_tokens:
        hype -= 0.45
    if "strategy" in g_tokens:
        hype -= 0.20
    if "racing" in g_tokens or "sports" in g_tokens:
        hype -= 0.70
    if "free to play" in g_tokens:
        hype -= 0.95
    if "early access" in g_tokens:
        hype -= 0.65
    if "massively multiplayer" in g_tokens:
        hype -= 1.85

    n_surge = _count_unique_matches(_RX_HYPE_SURGE, text, cap=4)
    n_craft = _count_unique_matches(_RX_HYPE_CRAFT, text, cap=4)
    n_drag = _count_unique_matches(_RX_HYPE_DRAG, text, cap=3)
    hype += 0.90 * n_surge + 0.75 * n_craft - 0.95 * n_drag

    if has_sequel:
        hype += 0.75
    if excl_count in (1, 2):
        hype += 0.25
    return _clamp_score(hype)


def _score_story(
    g_tokens: Set[str], text: str, pitch_q: float, has_subtitle: bool
) -> float:
    story = 3.6 + 0.35 * pitch_q
    if "rpg" in g_tokens:
        story += 2.05
    if "adventure" in g_tokens:
        story += 1.55
    if "indie" in g_tokens:
        story += 0.30
    if "simulation" in g_tokens:
        story -= 0.55
    if "strategy" in g_tokens:
        story -= 0.25
    if "racing" in g_tokens or "sports" in g_tokens:
        story -= 1.25
    if "free to play" in g_tokens or "massively multiplayer" in g_tokens:
        story -= 0.45
    if "casual" in g_tokens and "adventure" not in g_tokens and "rpg" not in g_tokens:
        story -= 0.50

    n_deep = _count_unique_matches(_RX_STORY_DEEP, text, cap=4)
    n_world = _count_unique_matches(_RX_STORY_WORLD, text, cap=5)
    n_minimal = _count_unique_matches(_RX_STORY_MINIMAL, text, cap=2)
    story += 0.90 * n_deep + 0.48 * n_world
    if n_deep == 0:
        story -= 0.55 * n_minimal
    if has_subtitle and ("rpg" in g_tokens or "adventure" in g_tokens):
        story += 0.35
    return _clamp_score(story)


def _score_nostalgia(
    g_tokens: Set[str], text: str, pitch_q: float, has_sequel: bool
) -> float:
    nost = 3.5 + 0.20 * pitch_q
    if "indie" in g_tokens:
        nost += 0.75
    if "action" in g_tokens:
        nost += 0.30
    if "adventure" in g_tokens:
        nost += 0.35
    if "rpg" in g_tokens:
        nost += 0.55
    if "simulation" in g_tokens:
        nost -= 0.65
    if "racing" in g_tokens or "sports" in g_tokens:
        nost -= 0.45
    if "early access" in g_tokens:
        nost -= 0.55
    if "massively multiplayer" in g_tokens or "free to play" in g_tokens:
        nost -= 0.75

    n_visual = _count_unique_matches(_RX_NOST_VISUAL, text, cap=3)
    n_genre = _count_unique_matches(_RX_NOST_GENRE, text, cap=3)
    n_heritage = _count_unique_matches(_RX_NOST_HERITAGE, text, cap=3)
    n_modern = _count_unique_matches(_RX_NOST_MODERN, text, cap=2)
    nost += 1.35 * n_visual + 0.90 * n_genre + 1.05 * n_heritage - 0.65 * n_modern

    if has_sequel:
        nost += 0.65
    return _clamp_score(nost)


def calculate_game_vibe_scores(row: Union[pd.Series, Dict[str, Any]]) -> Dict[str, float]:
    """
    Computes continuous leak-free vibe scores (1.0 - 10.0) strictly from
    game title, genres, and store description.
    """
    title = str(row.get("name") or row.get("title") or "").strip()
    genres_raw = str(row.get("genres") or "").strip()
    desc = str(
        row.get("clean_description")
        or row.get("short_description")
        or row.get("description")
        or ""
    ).strip()

    g_tokens = set(parse_delimited_tokens(genres_raw))
    text = f"{title} {desc}".lower()
    pitch_q, has_sequel, has_subtitle, excl_count = _extract_pitch_craft_signal(
        title=title, desc=desc, n_genres=len(g_tokens)
    )

    return {
        "hype_score": _score_hype(g_tokens, text, pitch_q, has_sequel, excl_count),
        "story_score": _score_story(g_tokens, text, pitch_q, has_subtitle),
        "nostalgia_score": _score_nostalgia(g_tokens, text, pitch_q, has_sequel),
    }


def compute_vibe_scores_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Applies leak-free pre-release vibe scoring across an entire Steam DataFrame."""
    df = df.copy()
    names = df["name"] if "name" in df.columns else pd.Series([""] * len(df), index=df.index)
    genres = df["genres"] if "genres" in df.columns else pd.Series([""] * len(df), index=df.index)
    if "clean_description" in df.columns:
        descs = df["clean_description"]
    elif "short_description" in df.columns:
        descs = df["short_description"]
    elif "description" in df.columns:
        descs = df["description"]
    else:
        descs = pd.Series([""] * len(df), index=df.index)

    scores = [
        calculate_game_vibe_scores({"name": n, "genres": g, "clean_description": d})
        for n, g, d in zip(names, genres, descs)
    ]
    scores_df = pd.DataFrame(scores, index=df.index)
    df["hype_score"] = scores_df["hype_score"]
    df["story_score"] = scores_df["story_score"]
    df["nostalgia_score"] = scores_df["nostalgia_score"]
    return df


if __name__ == "__main__":
    sample_games = [
        {
            "name": "Half-Life",
            "genres": "action",
            "clean_description": "Named Game of the Year by over 50 publications, this sci-fi classic blends gripping narrative storytelling with fast-paced tactical action.",
        },
        {
            "name": "Chronicles of Eldoria II",
            "genres": "indie;rpg;adventure",
            "clean_description": "An atmospheric hand-drawn roguelike deckbuilder featuring branching narrative choices, deep lore, pixel art secrets, and turn-based combat.",
        },
        {
            "name": "Generic Online MMO Simulator",
            "genres": "massively multiplayer;free to play;early access;simulation;casual",
            "clean_description": "SIMPLE GAME FOR ONLINE PVP WITH MICROTRANSACTION GEAR.",
        },
    ]
    for g in sample_games:
        print(f"{g['name']}: {calculate_game_vibe_scores(g)}")
