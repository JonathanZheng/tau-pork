"""
tau-pork algo agent — TIL-26 Surprise v5
Deterministic, no API key required.

Counter-meta strategy:
  DOS SHIELD : Strip global_chat / private_chat before any processing — immune
               to the chat context-bomb OOM attack other bots will use.
  ECONOMY    : Construction-first; 4 Mines → Barracks → Factory → Airbase.
               Rich-resource tiles get priority for Mines and Bases.
  UNITS      : Infantry spam early.  Factory: Tank + Artillery alternating.
               Airbase: Fighters (hp=250, mv=3, ar=2 — kites Infantry for free)
               + 2 Bombers for Base assassination (×4 vs buildings).
  COMBAT     : Kill-focus — all units target the weakest visible player.
               Artillery: flees if enemy within distance 2 (only 50 HP!);
               holds when in safe range (2-3) and fires splash-optimised.
               Enemy Artillery killed first (50 HP = 1-2 hits to remove threat).
  DIPLOMACY  : Accept incoming peace proposals until T120 (reduce early fronts
               while economy builds up). Break ALL treaties at T194 so they
               expire T199 — one full turn of free attack before rivals'
               T200-coded responses can fire.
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
_MINE_TARGET         = 4    # build up to this many Mines
_FACTORY_TURN        = 30   # earliest turn to build Factory
_AIRBASE_TURN        = 80   # build Airbase once income is stable
_SECOND_BASE_GOLD    = 800  # build a 2nd Base when we have this much surplus gold
_SECOND_BASE_TURN    = 60   # don't try 2nd Base until this turn
_DEFEND_RADIUS       = 5    # rally home if enemy within this distance of our Base
_ACCEPT_UNTIL        = 120  # stop accepting new peace proposals after this turn
_BREAK_TREATIES_TURN = 194  # break treaties → expire T199, 1 turn before T200 cutoff


class AlgoAgent(PlayerAgent):
    def __init__(self) -> None:
        super().__init__()
        # Persistent terrain memory — grows every turn as fog clears.
        # Used for rich-tile targeting even when not in current vision.
        self._terrain_memory: dict[tuple[int, int], str] = {}

    async def decide(self, obs: dict) -> ActionPayload:
        pid  = obs.get("player_id", "unknown")
        turn = obs.get("turn_number", 0)
        try:
            return await self._decide_inner(obs)
        except Exception as exc:
            import traceback
            print(f"[tau-pork] FATAL turn {turn}: {exc}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            return ActionPayload(player_id=pid, turn_number=turn, actions=[])

    async def _decide_inner(self, obs: dict) -> ActionPayload:
        # ══════════════════════════════════════════════════════════════════════
        # ANTI-DoS: strip chat payloads FIRST before allocating any Python
        # objects from them.  Other bots that parse full chat will OOM/timeout.
        # ══════════════════════════════════════════════════════════════════════
        obs.pop("global_chat",  None)
        obs.pop("private_chat", None)

        pid       = obs["player_id"]
        turn      = obs.get("turn_number", 0)
        max_turns = obs.get("max_turns", 300)
        gold      = obs.get("resources", {}).get("gold", 0)
        grid      = HexGrid(obs.get("map_width", 35), obs.get("map_height", 30))

        # phase (scaled to actual game length — works for both 50-turn eval and 300-turn comp)
        phase_frac = turn / max(max_turns, 1)

        # ── parse visible tiles ───────────────────────────────────────────────
        own_units:       list[dict] = []
        own_buildings:   list[dict] = []
        enemy_units:     list[dict] = []
        enemy_buildings: list[dict] = []
        terrain:  dict[tuple[int, int], str] = {}
        occupied: set[tuple[int, int]]       = set()

        for tile in obs.get("visible_tiles", []):
            tq, tr = int(tile["q"]), int(tile["r"])
            tname = tile.get("terrain", "normal")
            terrain[(tq, tr)] = tname
            self._terrain_memory[(tq, tr)] = tname   # persist across turns
            for e in tile.get("entities", []):
                eq, er = int(e["q"]), int(e["r"])
                occupied.add((eq, er))
                is_own  = e.get("owner_id") == pid
                is_bldg = e.get("type") in BUILDING_STATS
                if is_own:
                    (own_buildings if is_bldg else own_units).append(e)
                else:
                    (enemy_buildings if is_bldg else enemy_units).append(e)

        # ── diplomacy state ───────────────────────────────────────────────────
        peace_set: set[str] = {
            t.get("partner_id", "")
            for t in obs.get("treaties", [])
            if t.get("treaty_type") == "peace" and t.get("partner_id")
        }
        hostile_units     = [e for e in enemy_units     if e.get("owner_id") not in peace_set]
        hostile_buildings = [e for e in enemy_buildings if e.get("owner_id") not in peace_set]
        hostile_all       = hostile_units + hostile_buildings

        # ── own infrastructure ────────────────────────────────────────────────
        own_base = next(
            (b for b in own_buildings if b["type"] == "Base" and b.get("is_complete", True)),
            next((b for b in own_buildings if b["type"] == "Base"), None),
        )
        own_base_coord = HexCoord(int(own_base["q"]), int(own_base["r"])) if own_base else None

        mines      = [b for b in own_buildings if b["type"] == "Mine"]
        barracks_l = [b for b in own_buildings if b["type"] == "Barracks"]
        factory_l  = [b for b in own_buildings if b["type"] == "Factory"]
        airbase_l  = [b for b in own_buildings if b["type"] == "Airbase"]
        complete_b = [b for b in own_buildings if b.get("is_complete", True)]

        # ── kill focus: weakest visible enemy player ──────────────────────────
        player_strength: dict[str, int] = {}
        for e in hostile_all:
            oid = e.get("owner_id", "")
            if oid:
                player_strength[oid] = player_strength.get(oid, 0) + int(e.get("hp", 100))

        kill_target = (
            min(player_strength, key=player_strength.get)
            if player_strength else None
        )
        kill_ents = (
            [e for e in hostile_all if e.get("owner_id") == kill_target]
            if kill_target else []
        )

        # ── own unit composition ──────────────────────────────────────────────
        own_bomber_count  = sum(1 for u in own_units if u.get("type") == "Bomber")

        actions: list = []

        # ══════════════════════════════════════════════════════════════════════
        # 1. DIPLOMACY
        # ══════════════════════════════════════════════════════════════════════
        # Accept incoming proposals until T120 — reduces fronts while building.
        if turn <= _ACCEPT_UNTIL:
            for prop in obs.get("incoming_treaty_proposals", []):
                if prop.get("treaty_type") == "peace":
                    proposer = prop.get("proposer_id") or prop.get("proposing_player_id")
                    if proposer:
                        actions.append(RespondTreatyAction(
                            proposing_player_id=proposer,
                            treaty_type="peace",
                            accept=True,
                        ))

        # T194: break ALL treaties.  5-turn delay → expires T199.
        # Rivals programmed for T200 response won't retaliate on T199.
        if turn == _BREAK_TREATIES_TURN:
            for t in obs.get("treaties", []):
                partner = t.get("partner_id")
                if partner:
                    actions.append(BreakTreatyAction(partner_player_id=partner))

        # ══════════════════════════════════════════════════════════════════════
        # 2. CONSTRUCTION (before production so gold isn't eaten by Infantry)
        # ══════════════════════════════════════════════════════════════════════
        for want in _build_queue(turn, len(mines), len(barracks_l),
                                 len(factory_l), len(airbase_l)):
            cost = BUILDING_STATS[want].gold_cost
            if gold < cost:
                continue   # can't afford; try next priority in queue
            spot = _best_build_spot(grid, want, complete_b,
                                    self._terrain_memory, occupied)
            if spot:
                actions.append(ConstructBuildingAction(
                    building_type=want, coord=HexCoord(*spot),
                ))
                occupied.add(spot)
                gold -= cost
            break  # one construction per turn

        # Opportunistic 2nd Base on rich tile once stable.
        if (turn >= _SECOND_BASE_TURN and gold >= _SECOND_BASE_GOLD
                and sum(1 for b in own_buildings if b["type"] == "Base") < 2):
            cost2 = BUILDING_STATS["Base"].gold_cost
            if gold >= cost2:
                spot2 = _best_base_expansion(grid, own_base_coord,
                                             self._terrain_memory, occupied)
                if spot2:
                    actions.append(ConstructBuildingAction(
                        building_type="Base", coord=HexCoord(*spot2),
                    ))
                    occupied.add(spot2)
                    gold -= cost2

        # ══════════════════════════════════════════════════════════════════════
        # 3. UNIT PRODUCTION (leftover gold after construction)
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
                        occupied.add(spot); gold -= cost

            elif btype == "Factory":
                # Alternate Artillery (range-3 splash) and Tank (mv 2)
                ut   = "Artillery" if (turn % 4 < 2) else "Tank"
                cost = UNIT_STATS[ut].gold_cost
                if gold >= cost:
                    spot = _free_adj(grid, int(b["q"]), int(b["r"]), occupied)
                    if spot:
                        actions.append(ProduceUnitAction(
                            building_id=b["id"], unit_type=ut,
                            target=HexCoord(*spot),
                        ))
                        occupied.add(spot); gold -= cost

            elif btype == "Airbase":
                # Build 2 Bombers first (×4 damage vs buildings = 200/hit;
                # 2 Bombers one-shot any Base).  Then Fighters (hp=250, mv=3,
                # ar=2) which kite Infantry for free and are the best general unit.
                ut   = "Bomber" if own_bomber_count < 2 else "Fighter"
                cost = UNIT_STATS[ut].gold_cost
                if gold >= cost:
                    spot = _free_adj(grid, int(b["q"]), int(b["r"]), occupied)
                    if spot:
                        actions.append(ProduceUnitAction(
                            building_id=b["id"], unit_type=ut,
                            target=HexCoord(*spot),
                        ))
                        occupied.add(spot); gold -= cost
                        if ut == "Bomber":
                            own_bomber_count += 1

        # ══════════════════════════════════════════════════════════════════════
        # 4. COMBAT
        # ══════════════════════════════════════════════════════════════════════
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
                here  = HexCoord(int(u["q"]), int(u["r"]))
                ar    = int(u.get("attack_range",  0))
                mr    = int(u.get("movement_range", 0))
                utype = u.get("type", "")

                # ── attack ────────────────────────────────────────────────────
                atk_tgt = _choose_attack_target(grid, here, ar, hostile_all, utype)
                if atk_tgt:
                    actions.append(AttackAction(
                        unit_id=u["id"],
                        target=HexCoord(int(atk_tgt["q"]), int(atk_tgt["r"])),
                    ))

                if mr <= 0:
                    continue

                # ── Artillery movement: flee or hold ──────────────────────────
                if utype == "Artillery":
                    nearest_hostile_d = (
                        min(grid.distance(here, HexCoord(int(e["q"]), int(e["r"])))
                            for e in hostile_all)
                        if hostile_all else 999
                    )
                    if nearest_hostile_d <= 2:
                        # Enemy is dangerously close — retreat toward own Base
                        dest = own_base_coord or HexCoord(grid.width // 2, grid.height // 2)
                        if dest == here:
                            continue
                        # Fall through to path-building below
                    elif atk_tgt:
                        # Safe range, target in sight — hold position and keep firing
                        continue
                    else:
                        # No target in range — advance to find one
                        dest = None   # computed below

                    if utype == "Artillery" and dest is not None:
                        path = _build_path(grid, here, dest, occupied, used_dests, terrain, mr)
                        if path and len(path) > 1:
                            actions.append(MoveAction(unit_id=u["id"], path=path))
                            final = path[-1]
                            used_dests.add((final.q, final.r))
                        continue   # done with this Artillery unit

                # ── movement destination (all non-Artillery, or Artillery with no dest) ──
                if base_threatened and own_base_coord is not None:
                    dist_to_base = grid.distance(here, own_base_coord)
                    if dist_to_base > 3:
                        dest = own_base_coord
                    else:
                        tgt  = _nearest_hostile(grid, here, hostile_all)
                        dest = (
                            HexCoord(int(tgt["q"]), int(tgt["r"]))
                            if tgt else own_base_coord
                        )
                elif kill_ents:
                    tgt  = _nearest_hostile(grid, here, kill_ents)
                    dest = (
                        HexCoord(int(tgt["q"]), int(tgt["r"]))
                        if tgt else here
                    )
                elif hostile_all:
                    tgt  = _nearest_hostile(grid, here, hostile_all)
                    dest = (
                        HexCoord(int(tgt["q"]), int(tgt["r"]))
                        if tgt else here
                    )
                else:
                    centre = HexCoord(grid.width // 2, grid.height // 2)
                    dest   = centre if grid.distance(here, centre) > 2 else here

                if dest == here:
                    continue

                path = _build_path(grid, here, dest, occupied, used_dests, terrain, mr)
                if path and len(path) > 1:
                    actions.append(MoveAction(unit_id=u["id"], path=path))
                    final = path[-1]
                    used_dests.add((final.q, final.r))

            except Exception as exc:
                print(f"[tau-pork] unit {u.get('id','?')} T{turn}: {exc}",
                      file=sys.stderr)

        return ActionPayload(player_id=pid, turn_number=turn, actions=actions)


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _build_queue(turn: int, nm: int, nb: int, nf: int, nab: int) -> list[str]:
    """Priority-ordered list of buildings to attempt.
    Caller iterates and builds the first it can afford."""
    q: list[str] = []

    # ── foundations ───────────────────────────────────────────────────────────
    if nm < 1:
        q.append("Mine");  return q     # must have Mine before anything else
    if nb < 1:
        q.append("Barracks")
    if nm < 2:
        q.append("Mine")                # 2nd Mine for income ASAP

    # ── mid game ──────────────────────────────────────────────────────────────
    if nf == 0 and turn >= _FACTORY_TURN:
        q.append("Factory")             # highest priority when threshold hit
    if nm < _MINE_TARGET:
        q.append("Mine")                # more economy while saving for Factory
    if nb < 2:
        q.append("Barracks")            # 2nd Barracks once income stable
    if nf == 0:
        q.append("Factory")             # Factory fallback if still unbuilt
    if nm < _MINE_TARGET + 1:
        q.append("Mine")

    # ── late game ─────────────────────────────────────────────────────────────
    if nf < 2 and nm >= 3 and turn >= 70:
        q.append("Factory")             # 2nd Factory for doubled production
    if nab == 0 and turn >= _AIRBASE_TURN and nf >= 1:
        q.append("Airbase")             # Fighters (hp=250 ar=2 mv=3) + Bombers (×4 buildings)
    if nm < _MINE_TARGET + 2:
        q.append("Mine")

    return q


def _free_adj(grid: HexGrid, q: int, r: int, occupied: set) -> tuple[int, int] | None:
    for nb in grid.neighbors(HexCoord(q, r)):
        if (nb.q, nb.r) not in occupied:
            return (nb.q, nb.r)
    return None


def _terrain_cost(terrain: dict, coord: HexCoord) -> int:
    return 2 if terrain.get((coord.q, coord.r), "normal") == "difficult" else 1


def _build_score(btype: str, terrain_name: str) -> int:
    if btype == "Mine":
        if terrain_name == "rich_resource": return 100
        if terrain_name == "difficult":     return -5
        if terrain_name == "elevated":      return -3
    else:
        if terrain_name == "rich_resource": return -20   # don't waste rich on non-Mine
        if terrain_name == "difficult":     return -5
    return 0


def _best_build_spot(
    grid: HexGrid,
    btype: str,
    complete_bldgs: list[dict],
    terrain: dict,
    occupied: set,
) -> tuple[int, int] | None:
    candidates: list[tuple[int, tuple[int, int]]] = []
    for b in complete_bldgs:
        for nb in grid.neighbors(HexCoord(int(b["q"]), int(b["r"]))):
            if (nb.q, nb.r) in occupied:
                continue
            t = terrain.get((nb.q, nb.r), "normal")
            candidates.append((_build_score(btype, t), (nb.q, nb.r)))
    return max(candidates, key=lambda x: x[0])[1] if candidates else None


def _best_base_expansion(
    grid: HexGrid,
    own_base: HexCoord | None,
    terrain: dict,
    occupied: set,
) -> tuple[int, int] | None:
    candidates: list[tuple[int, tuple[int, int]]] = []
    for coord, tname in terrain.items():
        if coord in occupied:
            continue
        score = 0
        if tname == "rich_resource": score += 50
        if tname == "elevated":      score += 10
        if tname == "difficult":     score -= 5
        if own_base:
            score += min(grid.distance(own_base, HexCoord(*coord)), 10)
        candidates.append((score, coord))
    return max(candidates, key=lambda x: x[0])[1] if candidates else None


def _choose_attack_target(
    grid: HexGrid,
    here: HexCoord,
    attack_range: int,
    enemies: list[dict],
    utype: str,
) -> dict | None:
    """Select the best attack target.

    Priority:
      1. Enemy Artillery (only 50 HP — eliminate the splash threat fast).
      2. Lowest-HP target in range (finish off weakest).

    For Artillery attackers: maximise splash value (fire at tile where most
    enemies are clustered within the radius-1 splash zone).
    """
    if attack_range <= 0 or not enemies:
        return None

    in_range = [
        e for e in enemies
        if 0 < grid.distance(here, HexCoord(int(e["q"]), int(e["r"]))) <= attack_range
    ]
    if not in_range:
        return None

    if utype == "Artillery":
        # Splash targeting: maximise total expected damage, with kill bonuses.
        # Kills remove threats permanently — worth more than partial damage.
        ARTILLERY_DMG  = 60
        SPLASH_DMG     = 30   # 50 % of 60
        def splash_score(e: dict) -> int:
            ec  = HexCoord(int(e["q"]), int(e["r"]))
            hp  = int(e.get("hp", 100))
            sc  = hp
            if hp <= ARTILLERY_DMG:
                sc += 300   # guaranteed kill — high bonus
            for other in enemies:
                if other is e:
                    continue
                oc = HexCoord(int(other["q"]), int(other["r"]))
                if grid.distance(ec, oc) == 1:
                    ohp = int(other.get("hp", 100))
                    sc += ohp // 2
                    if ohp <= SPLASH_DMG:
                        sc += 150   # splash kill bonus
            return sc
        return max(in_range, key=splash_score)

    # All other units: enemy Artillery first (fragile + threatening), then lowest HP
    artilleries = [e for e in in_range if e.get("type") == "Artillery"]
    if artilleries:
        return min(artilleries, key=lambda e: e.get("hp", 50))
    return min(in_range, key=lambda e: e.get("hp", 99999))


def _nearest_hostile(grid: HexGrid, here: HexCoord, enemies: list[dict]) -> dict | None:
    """Nearest hostile to `here`, strongly biased to prefer enemy Bases."""
    if not enemies:
        return None
    def score(e: dict) -> float:
        d = grid.distance(here, HexCoord(int(e["q"]), int(e["r"])))
        return d - (5 if e.get("type") == "Base" else 0)
    return min(enemies, key=score)


def _best_step(
    grid: HexGrid, current: HexCoord, target: HexCoord, blocked: set, terrain: dict,
) -> HexCoord | None:
    best: HexCoord | None = None
    best_score = float("inf")
    cur_d = grid.distance(current, target)
    for nb in grid.neighbors(current):
        if (nb.q, nb.r) in blocked:
            continue
        d  = grid.distance(nb, target)
        tc = _terrain_cost(terrain, nb)
        score = (d * 10 + tc) if d < cur_d else (1000 + d * 10 + tc)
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
    path    = [here]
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
        current   = step
        remaining -= cost

    return path if len(path) > 1 else None
