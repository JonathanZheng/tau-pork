"""
tau-pork algo agent — TIL-26 Surprise v3
Deterministic, no API key required.

Strategy summary:
  ECONOMY  : Mine-first build order; prefer rich tiles; 2+ Mines → Barracks → Factory.
  UNITS    : Infantry spam early; Tank + Artillery once Factory is up.
  COMBAT   : Each unit submits BOTH AttackAction AND MoveAction every turn
             (attack resolves before move → full efficiency).
             Focus-fire lowest-HP hostiles; each unit picks its OWN nearest target
             to spread force across the map.
  DIPLOMACY: Accept incoming peace proposals (reactive only — no proactive proposals).
             Break all remaining treaties at turn 150 for full aggression before
             the natural treaty cutoff at turn 200.
"""

from __future__ import annotations

import sys
from agent_base import PlayerAgent
from engine.actions import (
    ActionPayload,
    AttackAction,
    BreakTreatyAction,
    ConstructBuildingAction,
    MoveAction,
    ProduceUnitAction,
    RespondTreatyAction,
)
from engine.constants import BUILDING_STATS, UNIT_STATS
from engine.hex_grid import HexCoord, HexGrid

# ── tunables ──────────────────────────────────────────────────────────────────
_MINES_BEFORE_BARRACKS = 1   # build this many Mines before first Barracks
_MINE_TARGET = 3             # max Mines to build
_FACTORY_TURN = 35           # earliest turn to start building Factory
_SECOND_BASE_GOLD = 1200     # build a 2nd Base when we have this much gold
_SECOND_BASE_TURN = 80       # don't try for 2nd Base until this turn
_DEFEND_RADIUS = 4           # rally home if enemy within this range of our Base
_BREAK_TREATIES_TURN = 150   # break all peace treaties at this turn for final push


class AlgoAgent(PlayerAgent):
    async def decide(self, obs: dict) -> ActionPayload:
        pid = obs.get("player_id", "unknown")
        turn = obs.get("turn_number", 0)
        try:
            return await self._decide_inner(obs)
        except Exception as exc:
            import traceback
            print(f"[tau-pork] FATAL turn {turn}: {exc}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            return ActionPayload(player_id=pid, turn_number=turn, actions=[])

    async def _decide_inner(self, obs: dict) -> ActionPayload:
        pid = obs["player_id"]
        turn = obs.get("turn_number", 0)
        gold = obs.get("resources", {}).get("gold", 0)
        grid = HexGrid(obs.get("map_width", 35), obs.get("map_height", 30))

        # ── parse visible tiles ───────────────────────────────────────────────
        own_units: list[dict] = []
        own_buildings: list[dict] = []
        enemy_units: list[dict] = []
        enemy_buildings: list[dict] = []
        terrain: dict[tuple[int, int], str] = {}   # (q,r) → terrain name
        occupied: set[tuple[int, int]] = set()     # all tiles with any entity

        for tile in obs.get("visible_tiles", []):
            tq, tr = int(tile["q"]), int(tile["r"])
            terrain[(tq, tr)] = tile.get("terrain", "normal")
            for e in tile.get("entities", []):
                eq, er = int(e["q"]), int(e["r"])
                occupied.add((eq, er))
                is_own = e.get("owner_id") == pid
                is_bldg = e.get("type") in BUILDING_STATS
                if is_own:
                    (own_buildings if is_bldg else own_units).append(e)
                else:
                    (enemy_buildings if is_bldg else enemy_units).append(e)

        # ── diplomacy state ───────────────────────────────────────────────────
        # Use .get() defensively — field name is "partner_id" per engine schema,
        # but guard against any variation.
        peace_set: set[str] = {
            t.get("partner_id", "")
            for t in obs.get("treaties", [])
            if t.get("treaty_type") == "peace" and t.get("partner_id")
        }
        hostile_units     = [e for e in enemy_units     if e.get("owner_id") not in peace_set]
        hostile_buildings = [e for e in enemy_buildings if e.get("owner_id") not in peace_set]
        hostile_all       = hostile_units + hostile_buildings

        # own Base — needed for threat assessment; pick complete one first
        own_base = next(
            (b for b in own_buildings if b["type"] == "Base" and b.get("is_complete", True)),
            next((b for b in own_buildings if b["type"] == "Base"), None),
        )
        own_base_coord = HexCoord(int(own_base["q"]), int(own_base["r"])) if own_base else None

        # building inventory
        mines      = [b for b in own_buildings if b["type"] == "Mine"]
        barracks_l = [b for b in own_buildings if b["type"] == "Barracks"]
        factory_l  = [b for b in own_buildings if b["type"] == "Factory"]
        complete_b = [b for b in own_buildings if b.get("is_complete", True)]

        actions: list = []

        # ══════════════════════════════════════════════════════════════════════
        # 1. DIPLOMACY
        # ══════════════════════════════════════════════════════════════════════
        # Accept all incoming peace proposals (reactive only — we never propose).
        for prop in obs.get("incoming_treaty_proposals", []):
            if prop.get("treaty_type") == "peace":
                proposer = prop.get("proposer_id") or prop.get("proposing_player_id")
                if proposer:
                    actions.append(RespondTreatyAction(
                        proposing_player_id=proposer,
                        treaty_type="peace",
                        accept=True,
                    ))

        # At turn 150, break ALL active peace treaties so every unit can attack
        # freely for the remaining ~50 turns before the natural cutoff at 200.
        if turn == _BREAK_TREATIES_TURN:
            for t in obs.get("treaties", []):
                partner = t.get("partner_id")
                if partner:
                    actions.append(BreakTreatyAction(partner_player_id=partner))

        # ══════════════════════════════════════════════════════════════════════
        # 2. UNIT PRODUCTION (from complete production buildings)
        # ══════════════════════════════════════════════════════════════════════
        for b in complete_b:
            btype = b["type"]
            if btype == "Barracks":
                ut, cost = "Infantry", UNIT_STATS["Infantry"].gold_cost
                if gold >= cost:
                    spot = _free_adj(grid, int(b["q"]), int(b["r"]), occupied)
                    if spot:
                        actions.append(ProduceUnitAction(
                            building_id=b["id"], unit_type=ut,
                            target=HexCoord(*spot),
                        ))
                        occupied.add(spot)
                        gold -= cost
            elif btype == "Factory":
                # Alternate: Artillery (range-3 splash) 2 turns, Tank 2 turns
                ut = "Artillery" if (turn % 4 < 2) else "Tank"
                cost = UNIT_STATS[ut].gold_cost
                if gold >= cost:
                    spot = _free_adj(grid, int(b["q"]), int(b["r"]), occupied)
                    if spot:
                        actions.append(ProduceUnitAction(
                            building_id=b["id"], unit_type=ut,
                            target=HexCoord(*spot),
                        ))
                        occupied.add(spot)
                        gold -= cost

        # ══════════════════════════════════════════════════════════════════════
        # 3. CONSTRUCTION (build the next building in priority order)
        # ══════════════════════════════════════════════════════════════════════
        want = _next_build(turn, len(mines), len(barracks_l), len(factory_l), gold)
        if want:
            cost = BUILDING_STATS[want].gold_cost
            if gold >= cost:
                spot = _best_build_spot(grid, want, complete_b, terrain, occupied)
                if spot:
                    actions.append(ConstructBuildingAction(
                        building_type=want, coord=HexCoord(*spot),
                    ))
                    occupied.add(spot)
                    gold -= cost

        # Opportunistic: build a 2nd Base once we're rich and stable.
        if (turn >= _SECOND_BASE_TURN and gold >= _SECOND_BASE_GOLD
                and sum(1 for b in own_buildings if b["type"] == "Base") < 2):
            cost2 = BUILDING_STATS["Base"].gold_cost
            if gold >= cost2:
                spot2 = _best_base_expansion(grid, own_base_coord, terrain, occupied)
                if spot2:
                    actions.append(ConstructBuildingAction(
                        building_type="Base", coord=HexCoord(*spot2),
                    ))
                    occupied.add(spot2)
                    gold -= cost2

        # ══════════════════════════════════════════════════════════════════════
        # 4. COMBAT: attack + move for each own unit
        # ══════════════════════════════════════════════════════════════════════
        rally_tgt = _primary_move_target(grid, own_base_coord, hostile_units, hostile_buildings)

        base_threatened = (
            own_base_coord is not None
            and any(
                grid.distance(own_base_coord, HexCoord(int(e["q"]), int(e["r"]))) <= _DEFEND_RADIUS
                for e in hostile_all
            )
        )

        used_dests: set[tuple[int, int]] = set()

        for u in own_units:
            try:
                here = HexCoord(int(u["q"]), int(u["r"]))
                ar = int(u.get("attack_range", 0))
                mr = int(u.get("movement_range", 0))

                # ── attack: best hostile in range (lowest HP) ─────────────────
                atk_tgt = _best_in_range(grid, here, ar, hostile_all)
                if atk_tgt:
                    actions.append(AttackAction(
                        unit_id=u["id"],
                        target=HexCoord(int(atk_tgt["q"]), int(atk_tgt["r"])),
                    ))

                # ── move: each unit picks its OWN nearest hostile ─────────────
                if mr <= 0:
                    continue

                if base_threatened and own_base_coord is not None:
                    dist_to_base = grid.distance(here, own_base_coord)
                    if dist_to_base > 3:
                        dest = own_base_coord
                    else:
                        per_unit_tgt = _nearest_hostile(grid, here, hostile_all)
                        dest = (
                            HexCoord(int(per_unit_tgt["q"]), int(per_unit_tgt["r"]))
                            if per_unit_tgt else own_base_coord
                        )
                elif hostile_all:
                    per_unit_tgt = _nearest_hostile(grid, here, hostile_all)
                    dest = (
                        HexCoord(int(per_unit_tgt["q"]), int(per_unit_tgt["r"]))
                        if per_unit_tgt else here
                    )
                elif rally_tgt is not None:
                    dest = HexCoord(int(rally_tgt["q"]), int(rally_tgt["r"]))
                else:
                    # No hostiles visible: explore toward map center.
                    center = HexCoord(grid.width // 2, grid.height // 2)
                    dest = center if grid.distance(here, center) > 2 else here

                if dest == here:
                    continue

                path = _build_path(grid, here, dest, occupied, used_dests, terrain, mr)
                if path and len(path) > 1:
                    actions.append(MoveAction(unit_id=u["id"], path=path))
                    final = path[-1]
                    used_dests.add((final.q, final.r))

            except Exception as exc:
                print(
                    f"[tau-pork] unit {u.get('id','?')} turn {turn}: {exc}",
                    file=sys.stderr,
                )

        return ActionPayload(player_id=pid, turn_number=turn, actions=actions)


# ══════════════════════════════════════════════════════════════════════════════
# Module-level helpers
# ══════════════════════════════════════════════════════════════════════════════

def _free_adj(grid: HexGrid, q: int, r: int, occupied: set) -> tuple[int, int] | None:
    """First free tile adjacent to (q, r), or None."""
    for nb in grid.neighbors(HexCoord(q, r)):
        if (nb.q, nb.r) not in occupied:
            return (nb.q, nb.r)
    return None


def _terrain_cost(terrain: dict, coord: HexCoord) -> int:
    t = terrain.get((coord.q, coord.r), "normal")
    return 2 if t == "difficult" else 1


def _next_build(turn: int, nm: int, nb: int, nf: int, gold: int) -> str | None:
    """Return the building type to build next (or None)."""
    # Phase 1: early economy
    if nm < _MINES_BEFORE_BARRACKS:
        return "Mine"
    if nb < 1:
        return "Barracks"
    if nm < 2:
        return "Mine"
    # Phase 2: mid game — get Factory as soon as possible
    if nf < 1 and turn >= _FACTORY_TURN:
        return "Factory"
    if nm < _MINE_TARGET and nf == 0:
        return "Mine"   # more Mines while saving for Factory
    # 2nd Barracks: double infantry production once income is stable
    if nb < 2 and nm >= 2:
        return "Barracks"
    # Phase 3: push to Factory even if slightly early
    if nf < 1 and turn >= 30 and gold >= BUILDING_STATS["Factory"].gold_cost:
        return "Factory"
    if nm < _MINE_TARGET:
        return "Mine"
    return None


def _build_score(btype: str, terrain_name: str) -> int:
    """Tile desirability for placing `btype`."""
    if btype == "Mine":
        if terrain_name == "rich_resource": return 100
        if terrain_name == "difficult":     return -5
        if terrain_name == "elevated":      return -3
    else:
        if terrain_name == "rich_resource": return -20  # don't waste rich tile on non-Mine
        if terrain_name == "difficult":     return -5
    return 0


def _best_build_spot(
    grid: HexGrid,
    btype: str,
    complete_bldgs: list[dict],
    terrain: dict,
    occupied: set,
) -> tuple[int, int] | None:
    """Best tile adjacent to a complete own building to place `btype`."""
    candidates: list[tuple[int, tuple[int, int]]] = []
    for b in complete_bldgs:
        for nb in grid.neighbors(HexCoord(int(b["q"]), int(b["r"]))):
            if (nb.q, nb.r) in occupied:
                continue
            t = terrain.get((nb.q, nb.r), "normal")
            candidates.append((_build_score(btype, t), (nb.q, nb.r)))
    if not candidates:
        return None
    return max(candidates, key=lambda x: x[0])[1]


def _best_base_expansion(
    grid: HexGrid,
    own_base: HexCoord | None,
    terrain: dict,
    occupied: set,
) -> tuple[int, int] | None:
    """Find a visible unoccupied tile for a new Base, preferring rich tiles
    and distance from existing Base."""
    candidates: list[tuple[int, tuple[int, int]]] = []
    for coord, tname in terrain.items():
        if coord in occupied:
            continue
        score = 0
        if tname == "rich_resource": score += 50
        if tname == "elevated":      score += 10
        if tname == "difficult":     score -= 5
        if own_base:
            d = grid.distance(own_base, HexCoord(*coord))
            score += min(d, 10)
        candidates.append((score, coord))
    if not candidates:
        return None
    return max(candidates, key=lambda x: x[0])[1]


def _primary_move_target(
    grid: HexGrid,
    base_coord: HexCoord | None,
    hostile_units: list[dict],
    hostile_buildings: list[dict],
) -> dict | None:
    """Best global rally target: nearby hostile units first, then enemy Bases."""
    if not hostile_units and not hostile_buildings:
        return None

    candidates: list[tuple[float, dict]] = []

    for e in hostile_units:
        ec = HexCoord(int(e["q"]), int(e["r"]))
        d = grid.distance(base_coord, ec) if base_coord else 0
        hp = e.get("hp", 1000)
        score = d * 3.0 + hp * 0.01
        candidates.append((score, e))

    for e in hostile_buildings:
        ec = HexCoord(int(e["q"]), int(e["r"]))
        d = grid.distance(base_coord, ec) if base_coord else 0
        hp = e.get("hp", 1000)
        is_base = e.get("type") == "Base"
        bonus = -500 if is_base else 0
        score = d * 3.0 + hp * 0.01 + bonus
        candidates.append((score, e))

    if not candidates:
        return None
    return min(candidates, key=lambda x: x[0])[1]


def _nearest_hostile(
    grid: HexGrid,
    here: HexCoord,
    enemies: list[dict],
) -> dict | None:
    """Nearest hostile to `here`, biased to prefer enemy Bases."""
    if not enemies:
        return None
    def score(e: dict) -> float:
        d = grid.distance(here, HexCoord(int(e["q"]), int(e["r"])))
        is_base = e.get("type") == "Base"
        return d - (3 if is_base else 0)
    return min(enemies, key=score)


def _best_in_range(
    grid: HexGrid,
    here: HexCoord,
    attack_range: int,
    enemies: list[dict],
) -> dict | None:
    """Lowest-HP hostile within attack_range of `here`."""
    if attack_range <= 0:
        return None
    in_range = [
        e for e in enemies
        if 0 < grid.distance(here, HexCoord(int(e["q"]), int(e["r"]))) <= attack_range
    ]
    return min(in_range, key=lambda e: e.get("hp", 99999)) if in_range else None


def _best_step(
    grid: HexGrid,
    current: HexCoord,
    target: HexCoord,
    blocked: set,
    terrain: dict,
) -> HexCoord | None:
    """Best single neighbor step toward target, avoiding blocked tiles."""
    best: HexCoord | None = None
    best_score = float("inf")
    cur_d = grid.distance(current, target)
    for nb in grid.neighbors(current):
        if (nb.q, nb.r) in blocked:
            continue
        d = grid.distance(nb, target)
        tc = _terrain_cost(terrain, nb)
        if d < cur_d:
            score = d * 10 + tc
        else:
            score = 1000 + d * 10 + tc
        if score < best_score:
            best_score = score
            best = nb
    return best


def _build_path(
    grid: HexGrid,
    here: HexCoord,
    target: HexCoord,
    occupied: set,
    used_dests: set,
    terrain: dict,
    movement_range: int,
) -> list[HexCoord] | None:
    """Greedy path of up to `movement_range` MP toward target.
    Avoids occupied tiles and destinations claimed by other units this turn."""
    path = [here]
    current = here
    blocked = set(occupied) | set(used_dests)
    blocked.add((here.q, here.r))
    remaining = movement_range

    while remaining > 0:
        step = _best_step(grid, current, target, blocked, terrain)
        if step is None:
            break
        cost = _terrain_cost(terrain, step)
        if cost > remaining:
            break
        path.append(step)
        blocked.add((step.q, step.r))
        current = step
        remaining -= cost

    return path if len(path) > 1 else None
