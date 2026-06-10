"""strategy_config.py — typed configuration for ae_manager_v2.

Every tunable strategy flag and numeric constant lives here.
Named factory functions reproduce each existing bot variant exactly,
so experiments are declared in code and never require new files.

Usage:
    from strategy_config import NAMED_CONFIGS, V2_BOT_KINDS
    cfg = NAMED_CONFIGS["f23"]
"""

from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class StrategyConfig:
    # ── Feature flags (correspond to tested variants) ─────────────────────────

    # f1: dynamic base-bomb cap — track active-expiry list instead of a
    # lifetime counter so we can stack more bombs after earlier ones detonate.
    dynamic_bomb_cap: bool = False

    # f2: lower the high-supply kill threshold (team_bombs >= X to trap an enemy).
    # Baseline (new): 5. f2: 3.
    aggressive_trapping_threshold: int = 5

    # f3: bomb walls that block the path to farm tiles (missions/resources).
    farm_wall_bomb: bool = False

    # newer: distinguish confirmed vs inferred enemy bombs; treat unconfirmed
    # bombs with timer=1 regardless of the observed BSM value.
    confirmed_bomb_dodge: bool = False

    # newer: enemy-aware escape-distance BFS (treat visible enemies as obstacles
    # when computing escape distance and searching for safe cells).
    enemy_aware_dodge: bool = False

    # newer: proactive blast evacuation — refuse STAY/TURN when standing in any
    # blast cell, forcing the agent to move out immediately.
    proactive_evacuation: bool = False

    # newer: consider enemies within Chebyshev ≤ 2 (vs 1) for collision handling.
    collision_adjacent_radius: int = 1

    # newer: when team_bombs >= 5 *and not burst_mode*, use detour budget 0
    # (direct path). Baseline keeps budget 1 at high supply.
    no_detour_at_high_supply: bool = False

    # newer: when team_bombs == 0, fall back to _post_bases_target (score-based
    # farm) instead of the simpler nearest-resource route.
    zero_bomb_use_post_bases: bool = False

    # newer: drop committed target when unreachable without wall-bombs and
    # team_bombs == 0 (prevents chasing a bomb-wall-blocked tile forever).
    drop_unreachable_target_on_no_bombs: bool = False

    # ── Numeric hyperparameters ───────────────────────────────────────────────

    # Extra Dijkstra cost per enemy-blast cell when routing (P6).
    # Higher = more willing to detour around danger.
    blast_detour_penalty: float = 2.0

    # Hysteresis margin: switch committed target only if fresh is ≥ this many
    # cells closer (Manhattan distance).
    target_switch_margin: int = 2

    # Force a target re-pick after this many steps on the same committed target
    # regardless of progress.  Lower = more reactive; higher = fewer dithers.
    target_commit_max: int = 12

    # Minimum bomb stock required to fire any wall-clearing bomb (P5).
    wall_bomb_min_bombs: int = 5

    # Max Chebyshev distance from target_base for a wall opening to qualify as
    # "near-base breakthrough" (P5 priority case).
    wall_to_base_near: int = 2

    # Trigger near-base breakthrough only when the walls-respecting A* path is
    # this many steps longer than the through-destructible path.
    wall_to_base_detour: int = 4

    # Defend-home mode (disabled by default; A/B shows it hurts vs old enemies).
    defend_mode: bool = False

    # Maximum bombs to stack on one base before moving on.
    # Derived from base HP (100) / bomb damage (20).
    bombs_to_kill_base: int = 5

    # late_game_farm_mode: when all enemy bases are destroyed (or all known
    # bases have received their full bomb quota), switch to score-ranked
    # farming (mission 5/(d+1), resource 2/(d+1), recon 1/(d+1)) and suppress
    # wasteful wall bombs and enemy chasing. Only bomb enemies if definitively
    # trapped (min_safe == 999: zero escape routes).
    late_game_farm_mode: bool = False

    # ── V3 farming planner parameters ─────────────────────────────────────────

    # Steps for P(tile alive) to ramp from 0 → 1 after a tile is collected.
    # Matches the ~40-step observed respawn cycle.
    farming_respawn_tau: int = 40

    # Multiplier on the info-gain term in the utility score.
    # Higher = agent explores more aggressively when no known tiles are nearby.
    farming_info_gain_weight: float = 1.0

    # Cells around a candidate target counted as "potentially revealable" for
    # the information-gain approximation (circular radius, not viewcone-exact).
    farming_frontier_radius: int = 3


# ── Named config factories ─────────────────────────────────────────────────────

def config_old() -> StrategyConfig:
    """Matches ae_manager_old.py: minimal feature set, frozen baseline."""
    return StrategyConfig(
        # old uses simpler movement; no hysteresis, no blast detour, no wall break-
        # through, no detour farming. Keep defaults conservative.
        target_commit_max=0,        # old has no _stabilize_target
        blast_detour_penalty=0.0,   # old uses plain first_step_action only
        wall_bomb_min_bombs=999,    # old does not wall-bomb proactively
        defend_mode=False,
    )


def config_new() -> StrategyConfig:
    """Matches ae_manager.py (production 'new' bot). This is the baseline."""
    return StrategyConfig()         # all defaults = ae_manager.py behaviour


def config_gemini() -> StrategyConfig:
    """Matches ae_manager_gemini.py: intermediate — confirmed dodge, shorter
    commit window, no-detour at high supply, wider collision radius."""
    return StrategyConfig(
        confirmed_bomb_dodge=True,
        enemy_aware_dodge=True,
        proactive_evacuation=True,
        collision_adjacent_radius=2,
        no_detour_at_high_supply=True,
        target_commit_max=6,
    )


def config_newer() -> StrategyConfig:
    """Matches ae_manager_new.py ('newer'): all features enabled."""
    return StrategyConfig(
        dynamic_bomb_cap=True,
        aggressive_trapping_threshold=3,
        farm_wall_bomb=True,
        confirmed_bomb_dodge=True,
        enemy_aware_dodge=True,
        proactive_evacuation=True,
        collision_adjacent_radius=2,
        no_detour_at_high_supply=True,
        zero_bomb_use_post_bases=True,
        drop_unreachable_target_on_no_bombs=True,
        target_commit_max=6,
    )


def config_f1() -> StrategyConfig:
    """f1 only: dynamic base-bomb cap (active-expiry tracking)."""
    return StrategyConfig(dynamic_bomb_cap=True)


def config_f2() -> StrategyConfig:
    """f2 only: aggressive trapping threshold lowered to 3."""
    return StrategyConfig(aggressive_trapping_threshold=3)


def config_f3() -> StrategyConfig:
    """f3 only: wall-bomb to reach farm tiles."""
    return StrategyConfig(farm_wall_bomb=True)


def config_f12() -> StrategyConfig:
    """f1 + f2."""
    return StrategyConfig(
        dynamic_bomb_cap=True,
        aggressive_trapping_threshold=3,
    )


def config_f13() -> StrategyConfig:
    """f1 + f3."""
    return StrategyConfig(
        dynamic_bomb_cap=True,
        farm_wall_bomb=True,
    )


def config_f23() -> StrategyConfig:
    """f2 + f3."""
    return StrategyConfig(
        aggressive_trapping_threshold=3,
        farm_wall_bomb=True,
    )


def config_fall() -> StrategyConfig:
    """f1 + f2 + f3 (all patch features combined)."""
    return StrategyConfig(
        dynamic_bomb_cap=True,
        aggressive_trapping_threshold=3,
        farm_wall_bomb=True,
    )


def config_lategame() -> StrategyConfig:
    """gemini base + late-game farm mode."""
    return StrategyConfig(
        confirmed_bomb_dodge=True,
        enemy_aware_dodge=True,
        proactive_evacuation=True,
        collision_adjacent_radius=2,
        no_detour_at_high_supply=True,
        target_commit_max=6,
        late_game_farm_mode=True,
    )


def config_v3() -> StrategyConfig:
    """V3: all 'newer' features + belief-map utility farming planner.

    The farming planner replaces the greedy _post_bases_target ordering with
    a per-tick utility scorer:
        score = (tile_pts × P_alive  +  w × info_gain) / travel_steps
    optimising points-per-turn rather than total points.
    """
    return StrategyConfig(
        dynamic_bomb_cap=True,
        aggressive_trapping_threshold=3,
        farm_wall_bomb=True,
        confirmed_bomb_dodge=True,
        enemy_aware_dodge=True,
        proactive_evacuation=True,
        collision_adjacent_radius=2,
        no_detour_at_high_supply=True,
        zero_bomb_use_post_bases=True,
        drop_unreachable_target_on_no_bombs=True,
        target_commit_max=6,
        # V3 farming tuning
        farming_respawn_tau=40,
        farming_info_gain_weight=1.0,
        farming_frontier_radius=3,
    )


# ── Registry ──────────────────────────────────────────────────────────────────

NAMED_CONFIGS: dict[str, StrategyConfig] = {
    "old":    config_old(),
    "new":    config_new(),
    "gemini": config_gemini(),
    "newer":  config_newer(),
    "f1":     config_f1(),
    "f2":     config_f2(),
    "f3":     config_f3(),
    "f12":    config_f12(),
    "f13":    config_f13(),
    "f23":    config_f23(),
    "fall":     config_fall(),
    "lategame": config_lategame(),
    "v3":       config_v3(),
}

V2_BOT_KINDS: list[str] = list(NAMED_CONFIGS.keys())
