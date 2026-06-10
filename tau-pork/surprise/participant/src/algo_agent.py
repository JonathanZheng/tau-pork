"""
tau-pork algo agent — TIL-26 Surprise v6  "Hydra"
Deterministic, no API key required.

Designed to be the LAST BASE STANDING in a 20-player FFA by countering every
rival archetype we've scouted:

  vs CHAT-INJECTION bots ("Oppenheimer"):  we strip global_chat/private_chat on
      entry, so their SendChatAction prompt-injection payloads hit nothing and
      only waste their own turn budget. (DoS shield.)

  vs ECONOMY-SNOWBALL bots (8 mines / 6 bases / 20+ artillery):  we out-expand
      on bases (each Base is BOTH income AND a life — elimination needs ALL your
      bases dead) and we convert a winning economy into KILLS with no-overkill
      focus-fire + bomber base-snipes, instead of stalling to the turn limit as
      a co-survivor.

  vs RUSH bots (turn-1 double-mine → infantry A* to your base):  we turtle behind
      an Artillery screen while the FFA scrum trades everyone else down, then go
      aggressive after the treaty cutoff (T200) to finish weakened survivors.

Engine facts this build is tuned to (verified against the real engine):
  * Attacks resolve SIMULTANEOUSLY and BEFORE moves → a unit may attack AND move
    in the same turn (shoot-and-scoot is free); and overkill is wasted, so we
    damage-budget to spread fire across as many kills as possible per turn.
  * Artillery: range 3, 60 power, splash radius 1 @ 50% (=30) hitting EVERYONE in
    the ring incl. our own units; only 50 HP → screen it, hold at range, flee if
    crowded.
  * Bomber: 50 power x4 vs buildings (=200) → 2 Bombers one-shot a 300-HP Base.
  * Base/Mine on a rich_resource tile yields a flat 50 gold/turn (vs 10/20).
  * Elimination = owning 0 Bases. Spread, redundant bases = near-unkillable.
  * All treaties void at T200; break at T194 → expire T199 (one free turn).
"""

from __future__ import annotations

import sys
from agent_base import PlayerAgent
from engine.actions import (
    ActionPayload,
    AttackAction,
    BreakTreatyAction,
    ConstructBuildingAction,
    HoldAction,
    MoveAction,
    ProduceUnitAction,
    ProposeTreatyAction,
    RespondTreatyAction,
)
from engine.constants import BUILDING_STATS, UNIT_STATS
from engine.hex_grid import HexCoord, HexGrid

# ── economy targets ───────────────────────────────────────────────────────────
_MINE_TARGET      = 6     # max Mines (rich-preferred — 50g/turn on rich)
_FACTORY_TURN     = 35    # earliest Factory (needs >=2 Mines income)
_FACTORY2_TURN    = 90    # 2nd Factory once economy is fat
_AIRBASE_TURN     = 100   # Airbase for the endgame Bomber snipe squad
# ── army caps (kept finite so decide() stays well inside the 10s budget) ──────
_SCOUT_TARGET     = 2     # vision; refreshed if lost
_ARTY_CAP         = 10    # main DPS — glass cannon, screened by Infantry/Tanks
_BOMBER_TARGET    = 3     # base-snipe squad (2 one-shot a Base)
_MEDIC_PER_INF    = 6     # 1 Medic per this many Infantry (heal 20/turn)
_ARMY_SOFTCAP     = 80    # stop infantry spam beyond this (latency guard)
_ARMY_HARDCAP     = 100   # stop ALL unit production beyond this (latency guard)
# ── posture ───────────────────────────────────────────────────────────────────
_DEFEND_RADIUS    = 6     # an enemy within this of a Base = "threatened"
_AGGRO_TURN       = 180   # before this: turtle near bases; after: hunt bases
_PROPOSE_PEACE_TO = 160   # proactively offer peace to met players until this turn
_BREAK_TREATIES   = 194   # break all treaties → expire T199 (1 turn before cutoff)
# ── combat constants (mirror engine) ──────────────────────────────────────────
_ELEV_MULT        = 1.25
_BOMBER_BLD_MULT  = 4
_SPLASH_RATIO     = 0.5
_BUILD_TYPES      = set(BUILDING_STATS)


class AlgoAgent(PlayerAgent):
    def __init__(self) -> None:
        super().__init__()
        # Persistent terrain memory — grows as fog clears; used for rich-tile
        # targeting (Mines/Bases) and difficult-terrain pathing even out of vision.
        self._terrain: dict[tuple[int, int], str] = {}

    async def decide(self, obs: dict) -> ActionPayload:
        pid  = obs.get("player_id", "unknown")
        turn = obs.get("turn_number", 0)
        try:
            return await self._decide_inner(obs)
        except Exception as exc:  # never crash a turn
            import traceback
            print(f"[tau-pork] FATAL turn {turn}: {exc}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            return ActionPayload(player_id=pid, turn_number=turn, actions=[])

    # ──────────────────────────────────────────────────────────────────────────

    async def _decide_inner(self, obs: dict) -> ActionPayload:
        # ANTI-DoS: drop chat before allocating anything from it.
        obs.pop("global_chat", None)
        obs.pop("private_chat", None)

        pid       = obs["player_id"]
        turn      = obs.get("turn_number", 0)
        gold      = obs.get("resources", {}).get("gold", 0)
        grid      = HexGrid(obs.get("map_width", 35), obs.get("map_height", 30))

        # ── parse vision ──────────────────────────────────────────────────────
        own_units:       list[dict] = []
        own_buildings:   list[dict] = []
        enemy_units:     list[dict] = []
        enemy_buildings: list[dict] = []
        terrain:  dict[tuple[int, int], str] = {}
        occupied: set[tuple[int, int]]       = set()

        for tile in obs.get("visible_tiles", []):
            tq, tr = int(tile["q"]), int(tile["r"])
            tname  = tile.get("terrain", "normal")
            terrain[(tq, tr)] = tname
            self._terrain[(tq, tr)] = tname
            for e in tile.get("entities", []):
                eq, er = int(e["q"]), int(e["r"])
                occupied.add((eq, er))
                is_own  = e.get("owner_id") == pid
                is_bldg = e.get("type") in _BUILD_TYPES
                if is_own:
                    (own_buildings if is_bldg else own_units).append(e)
                else:
                    (enemy_buildings if is_bldg else enemy_units).append(e)

        # ── diplomacy state ───────────────────────────────────────────────────
        peace_set = {
            t.get("partner_id", "")
            for t in obs.get("treaties", [])
            if t.get("treaty_type") == "peace" and t.get("partner_id")
        }
        hostile_units     = [e for e in enemy_units     if e.get("owner_id") not in peace_set]
        hostile_buildings = [e for e in enemy_buildings if e.get("owner_id") not in peace_set]
        hostile_all       = hostile_units + hostile_buildings

        # ── own infrastructure ────────────────────────────────────────────────
        own_bases   = [b for b in own_buildings if b["type"] == "Base"]
        own_base    = next(
            (b for b in own_bases if b.get("is_complete", True)),
            own_bases[0] if own_bases else None,
        )
        base_coords = [HexCoord(int(b["q"]), int(b["r"])) for b in own_bases]
        complete_b  = [b for b in own_buildings if b.get("is_complete", True)]
        mines       = [b for b in own_buildings if b["type"] == "Mine"]
        barracks_l  = [b for b in own_buildings if b["type"] == "Barracks"]
        factory_l   = [b for b in own_buildings if b["type"] == "Factory"]
        airbase_l   = [b for b in own_buildings if b["type"] == "Airbase"]

        # ── kill-focus: the weakest visible enemy PLAYER (total HP) ───────────
        strength: dict[str, int] = {}
        for e in hostile_all:
            oid = e.get("owner_id", "")
            if oid:
                strength[oid] = strength.get(oid, 0) + int(e.get("hp", 100))
        kill_target = min(strength, key=strength.get) if strength else None
        kill_ents   = [e for e in hostile_all if e.get("owner_id") == kill_target] if kill_target else []
        # weakest enemy Base anywhere visible (bomber snipe target)
        snipe_base = min(
            (e for e in hostile_buildings if e.get("type") == "Base"),
            key=lambda e: int(e.get("hp", 300)), default=None,
        )

        actions: list = []

        # ══ 1. DIPLOMACY ══════════════════════════════════════════════════════
        # Accept every incoming peace offer (snowball unmolested while the rest
        # of the FFA trades itself down).
        for prop in obs.get("incoming_treaty_proposals", []):
            if prop.get("treaty_type") == "peace":
                proposer = prop.get("proposer_id") or prop.get("proposing_player_id")
                if proposer:
                    actions.append(RespondTreatyAction(
                        proposing_player_id=proposer, treaty_type="peace", accept=True))
        # Proactively offer peace to players we've MET but aren't allied with yet
        # (reduces early fronts). Safe: the zero-action net below guarantees we
        # never submit an empty payload even if everyone is at peace.
        if turn < _PROPOSE_PEACE_TO:
            allied = {t.get("partner_id") for t in obs.get("treaties", [])}
            pending = {p.get("proposer_id") for p in obs.get("incoming_treaty_proposals", [])}
            for kp in obs.get("known_players", []):
                if kp and kp != pid and kp not in allied and kp not in pending:
                    actions.append(ProposeTreatyAction(target_player_id=kp, treaty_type="peace"))
        # T194: break all treaties → expire T199, one free turn before the T200 cutoff.
        if turn == _BREAK_TREATIES:
            for t in obs.get("treaties", []):
                partner = t.get("partner_id")
                if partner:
                    actions.append(BreakTreatyAction(partner_player_id=partner))

        # ══ 2. ECONOMY ════════════════════════════════════════════════════════
        # Order: CORE tech (unlocks units) → BASES (survival + income) → EXTRA
        # economy (surplus). Bases run before extra mines so the life-insurance
        # fund is never starved by optional income buildings.
        counts_b = (len(mines), len(barracks_l), len(factory_l), len(airbase_l))
        gold = self._build_infra(
            actions, grid, turn, gold, complete_b, occupied,
            _core_infra_queue(turn, *counts_b))
        # Multi-base expansion: each Base is a life + income. Spread them out so
        # no single army can snipe them together.
        gold = self._expand_bases(
            actions, grid, turn, gold, own_bases, complete_b, base_coords, occupied)
        gold = self._build_infra(
            actions, grid, turn, gold, complete_b, occupied,
            _extra_infra_queue(turn, *counts_b))

        # ══ 3. PRODUCTION (leftover gold; reserve protects the base fund) ═════
        self._produce(actions, grid, turn, gold, complete_b, own_units,
                      len(own_bases), occupied)

        # ══ 4. COMBAT — no-overkill focus fire + posture-aware movement ═══════
        self._command_units(
            actions, grid, turn, own_units, hostile_all, kill_ents,
            base_coords, snipe_base, terrain, occupied)

        # ── zero-action safety net: NEVER submit an empty payload (an empty turn
        #    is scored as an "errored" turn by the eval). Hold a unit if idle.
        if not actions and own_units:
            actions.append(HoldAction(unit_id=own_units[0]["id"]))

        return ActionPayload(player_id=pid, turn_number=turn, actions=actions)

    # ── economy: infrastructure ────────────────────────────────────────────────

    def _build_infra(self, actions, grid, turn, gold, complete_b, occupied,
                     queue) -> int:
        """Greedily build a given economy/tech wishlist this turn (multiple builds
        allowed). Returns remaining gold."""
        for want in queue:
            cost = BUILDING_STATS[want].gold_cost
            if gold < cost:
                continue
            spot = _best_build_spot(grid, want, complete_b, self._terrain, occupied)
            if spot:
                actions.append(ConstructBuildingAction(
                    building_type=want, coord=HexCoord(*spot)))
                occupied.add(spot)
                gold -= cost
        return gold

    # ── economy: base expansion ─────────────────────────────────────────────────

    def _expand_bases(self, actions, grid, turn, gold, own_bases, complete_b,
                      base_coords, occupied) -> int:
        """Build Bases toward the turn-scaled target. Spread out (>=4 from any
        existing Base) on rich/elevated visible tiles."""
        target = _base_target(turn)
        cost = BUILDING_STATS["Base"].gold_cost
        # Keep a small buffer so we don't bankrupt unit upkeep on the same turn.
        while len(own_bases) < target and gold >= cost + 50:
            spot = _best_base_spot(grid, base_coords, self._terrain, occupied)
            if not spot:
                break
            actions.append(ConstructBuildingAction(
                building_type="Base", coord=HexCoord(*spot)))
            occupied.add(spot)
            gold -= cost
            bc = HexCoord(*spot)
            base_coords.append(bc)
            own_bases.append({"type": "Base", "q": spot[0], "r": spot[1]})
        return gold

    # ── production ──────────────────────────────────────────────────────────────

    def _produce(self, actions, grid, turn, gold, complete_b, own_units,
                 n_bases, occupied) -> None:
        counts: dict[str, int] = {}
        for u in own_units:
            counts[u["type"]] = counts.get(u["type"], 0) + 1
        total_units = len(own_units)
        if total_units >= _ARMY_HARDCAP:
            return                                      # army big enough — latency guard

        # Protect the next Base / Factory fund from being eaten by Infantry spam.
        if turn < 25:
            reserve = 0
        elif n_bases < _base_target(turn):
            reserve = BUILDING_STATS["Base"].gold_cost     # saving for next Base
        else:
            reserve = 150

        for b in complete_b:
            btype = b["type"]
            if btype == "Barracks":
                ut = self._barracks_unit(counts)
                cost = UNIT_STATS[ut].gold_cost
                if ut == "Infantry" and total_units >= _ARMY_SOFTCAP:
                    continue
                if gold - cost < reserve:
                    continue
                if self._queue(actions, grid, b, ut, occupied):
                    gold -= cost
                    counts[ut] = counts.get(ut, 0) + 1
                    total_units += 1
            elif btype == "Factory":
                # Artillery (range-3 splash) until cap, then Tanks (200 HP wall).
                ut = "Artillery" if counts.get("Artillery", 0) < _ARTY_CAP else "Tank"
                cost = UNIT_STATS[ut].gold_cost
                if gold - cost < (0 if ut == "Artillery" else reserve):
                    continue
                if self._queue(actions, grid, b, ut, occupied):
                    gold -= cost
                    counts[ut] = counts.get(ut, 0) + 1
                    total_units += 1
            elif btype == "Airbase":
                # 3 Bombers first (2 one-shot a Base), then Fighters (hp250, ar2,
                # mv3 — free-kite Infantry, intercept enemy air).
                ut = "Bomber" if counts.get("Bomber", 0) < _BOMBER_TARGET else "Fighter"
                cost = UNIT_STATS[ut].gold_cost
                if gold - cost < reserve:
                    continue
                if self._queue(actions, grid, b, ut, occupied):
                    gold -= cost
                    counts[ut] = counts.get(ut, 0) + 1
                    total_units += 1

    @staticmethod
    def _barracks_unit(counts: dict) -> str:
        if counts.get("Scout", 0) < _SCOUT_TARGET:
            return "Scout"
        inf = counts.get("Infantry", 0)
        if counts.get("Medic", 0) < inf // _MEDIC_PER_INF:
            return "Medic"
        return "Infantry"

    @staticmethod
    def _queue(actions, grid, building, unit_type, occupied) -> bool:
        spot = _free_adj(grid, int(building["q"]), int(building["r"]), occupied)
        if spot is None:
            return False
        actions.append(ProduceUnitAction(
            building_id=building["id"], unit_type=unit_type, target=HexCoord(*spot)))
        occupied.add(spot)
        return True

    # ── combat ──────────────────────────────────────────────────────────────────

    def _command_units(self, actions, grid, turn, own_units, hostile_all,
                       kill_ents, base_coords, snipe_base, terrain, occupied) -> None:
        # Are any of our Bases threatened? (defensive trigger)
        threatened_base = None
        if base_coords and hostile_all:
            for bc in base_coords:
                if any(grid.distance(bc, HexCoord(int(e["q"]), int(e["r"]))) <= _DEFEND_RADIUS
                       for e in hostile_all):
                    threatened_base = bc
                    break
        aggressive = turn >= _AGGRO_TURN

        # Shared damage budget — simultaneous resolution means overkill is wasted,
        # so we spread fire to maximise kills this turn.
        pending: dict[str, int] = {}
        used_dests: set[tuple[int, int]] = set()

        # Artillery fires first (splash placement), then everyone else.
        order = sorted(own_units, key=lambda u: 0 if u.get("type") == "Artillery" else 1)

        for u in order:
            try:
                here  = HexCoord(int(u["q"]), int(u["r"]))
                ar    = int(u.get("attack_range", 0))
                mr    = int(u.get("movement_range", 0))
                utype = u.get("type", "")

                # ── attack (no-overkill) ──────────────────────────────────────
                tgt = _choose_attack_target(grid, here, ar, hostile_all, utype, pending, terrain)
                attacked = False
                if tgt:
                    actions.append(AttackAction(
                        unit_id=u["id"],
                        target=HexCoord(int(tgt["q"]), int(tgt["r"]))))
                    _commit_damage(grid, u, tgt, hostile_all, pending, terrain)
                    attacked = True

                if mr <= 0:
                    continue

                # ── Artillery: hold at range / flee if crowded ────────────────
                if utype == "Artillery":
                    nearest_d = min(
                        (grid.distance(here, HexCoord(int(e["q"]), int(e["r"])))
                         for e in hostile_all), default=999)
                    if nearest_d <= 2:                       # too close — retreat
                        dest = _nearest_coord(grid, here, base_coords) or \
                               HexCoord(grid.width // 2, grid.height // 2)
                    elif attacked:                           # safe + firing — hold
                        continue
                    else:                                    # advance to find a target
                        dest = self._advance_dest(grid, here, hostile_all, kill_ents,
                                                  base_coords, threatened_base, aggressive)
                    self._do_move(actions, grid, u, here, dest, occupied, used_dests, terrain, mr)
                    continue

                # ── Bomber: dive the weakest enemy Base (x4 → 2 one-shot it) ──
                if utype == "Bomber" and snipe_base is not None:
                    bc = HexCoord(int(snipe_base["q"]), int(snipe_base["r"]))
                    if not attacked:  # not yet adjacent — approach
                        self._do_move(actions, grid, u, here, bc, occupied, used_dests, terrain, mr)
                    continue

                # ── everyone else: posture-aware destination ──────────────────
                dest = self._advance_dest(grid, here, hostile_all, kill_ents,
                                          base_coords, threatened_base, aggressive)
                if dest is None or dest == here:
                    continue

                # Shoot-and-scoot: Tanks/Fighters that fired retreat one tile to
                # avoid the counter-attack (attack already resolves from `here`).
                if attacked and utype in ("Tank", "Fighter"):
                    safe = _safest_step(grid, here, hostile_all, occupied | used_dests, terrain)
                    if safe is not None:
                        actions.append(MoveAction(unit_id=u["id"], path=[here, safe]))
                        used_dests.add((safe.q, safe.r))
                        continue

                self._do_move(actions, grid, u, here, dest, occupied, used_dests, terrain, mr)

            except Exception as exc:
                print(f"[tau-pork] unit {u.get('id','?')} T{turn}: {exc}", file=sys.stderr)

    def _advance_dest(self, grid, here, hostile_all, kill_ents, base_coords,
                      threatened_base, aggressive) -> HexCoord | None:
        """Pick a movement goal given current posture."""
        # Defensive: a Base is under threat → fall back and intercept near it.
        if threatened_base is not None:
            if grid.distance(here, threatened_base) > 3:
                return threatened_base
            tgt = _nearest_hostile(grid, here, hostile_all)
            return HexCoord(int(tgt["q"]), int(tgt["r"])) if tgt else threatened_base
        # Aggressive (endgame): march on the weakest player's bases/units.
        if aggressive and (kill_ents or hostile_all):
            pool = kill_ents or hostile_all
            tgt = _nearest_hostile(grid, here, pool)
            return HexCoord(int(tgt["q"]), int(tgt["r"])) if tgt else None
        # Turtle (early/mid): stay home near a Base unless an enemy is very close.
        if hostile_all:
            tgt = _nearest_hostile(grid, here, hostile_all)
            if tgt:
                td = grid.distance(here, HexCoord(int(tgt["q"]), int(tgt["r"])))
                if td <= _DEFEND_RADIUS:
                    return HexCoord(int(tgt["q"]), int(tgt["r"]))
        # Otherwise rally to nearest Base (or hold).
        return _nearest_coord(grid, here, base_coords)

    @staticmethod
    def _do_move(actions, grid, u, here, dest, occupied, used_dests, terrain, mr):
        if dest is None or dest == here:
            return
        path = _build_path(grid, here, dest, occupied, used_dests, terrain, mr)
        if path and len(path) > 1:
            actions.append(MoveAction(unit_id=u["id"], path=path))
            final = path[-1]
            used_dests.add((final.q, final.r))


# ══════════════════════════════════════════════════════════════════════════════
# Module-level helpers
# ══════════════════════════════════════════════════════════════════════════════

def _base_target(turn: int) -> int:
    if turn < 45:  return 2
    if turn < 80:  return 3
    if turn < 120: return 4
    if turn < 170: return 5
    return 6


def _core_infra_queue(turn: int, nm: int, nb: int, nf: int, nab: int) -> list[str]:
    """Foundational tech that unlocks production — built BEFORE base expansion."""
    q: list[str] = []
    if nb < 1:
        q.append("Barracks")                        # unlock Infantry/Scout/Medic
    if nm < 2:
        q.append("Mine")                            # bootstrap income
    if nf < 1 and turn >= _FACTORY_TURN and nm >= 2:
        q.append("Factory")                         # unlock Artillery/Tank
    return q


def _extra_infra_queue(turn: int, nm: int, nb: int, nf: int, nab: int) -> list[str]:
    """Surplus economy/tech — built AFTER base expansion with whatever's left."""
    q: list[str] = []
    if nf < 1 and nm >= 2:
        q.append("Factory")                         # fallback if Factory still unbuilt
    if nm < 4:
        q.append("Mine")
    if nb < 2 and turn >= 35:
        q.append("Barracks")
    if nf < 2 and turn >= _FACTORY2_TURN and nm >= 4:
        q.append("Factory")
    if nab < 1 and turn >= _AIRBASE_TURN and nf >= 1:
        q.append("Airbase")
    if nb < 3 and turn >= 100:
        q.append("Barracks")
    if nm < _MINE_TARGET:
        q.append("Mine")
    return q


def _free_adj(grid: HexGrid, q: int, r: int, occupied: set) -> tuple[int, int] | None:
    for nb in grid.neighbors(HexCoord(q, r)):
        if (nb.q, nb.r) not in occupied:
            return (nb.q, nb.r)
    return None


def _terrain_cost(terrain: dict, coord: HexCoord) -> int:
    return 2 if terrain.get((coord.q, coord.r), "normal") == "difficult" else 1


def _build_score(btype: str, tname: str) -> int:
    if btype in ("Mine", "Base"):
        if tname == "rich_resource": return 100   # 50g/turn flat
        if tname == "elevated":      return 5     # vision/defense
        if tname == "difficult":     return -5
    else:
        if tname == "rich_resource": return -20   # don't waste a rich tile
        if tname == "difficult":     return -5
    return 0


def _best_build_spot(grid, btype, complete_bldgs, terrain, occupied):
    """Best empty tile adjacent to a COMPLETE own building for `btype`."""
    best, best_s = None, -10**9
    for b in complete_bldgs:
        for nb in grid.neighbors(HexCoord(int(b["q"]), int(b["r"]))):
            key = (nb.q, nb.r)
            if key in occupied:
                continue
            s = _build_score(btype, terrain.get(key, "normal"))
            if s > best_s:
                best_s, best = s, key
    return best


def _best_base_spot(grid, base_coords, terrain, occupied):
    """Best visible tile to found a new Base: prefer rich, spread >=4 from every
    existing Base (a Base can be built on ANY visible empty tile, not just adjacent
    to a building)."""
    best, best_s = None, -10**9
    for coord, tname in terrain.items():
        if coord in occupied:
            continue
        sep = min((grid.distance(HexCoord(*coord), bc) for bc in base_coords), default=99)
        if sep < 3:
            continue                                   # too close to an existing Base
        s = 0
        if tname == "rich_resource": s += 60
        elif tname == "elevated":    s += 12
        elif tname == "difficult":   s -= 8
        s += min(sep, 8)                                # spread coverage
        if s > best_s:
            best_s, best = s, coord
    return best


def _eff_damage(u: dict, target: dict, terrain: dict) -> int:
    p = int(u.get("attack_power", 0))
    if terrain.get((int(u["q"]), int(u["r"])), "normal") == "elevated":
        p = int(p * _ELEV_MULT)
    if u.get("type") == "Bomber" and target.get("type") in _BUILD_TYPES:
        p = int(p * _BOMBER_BLD_MULT)
    return p


def _commit_damage(grid, u, tgt, enemies, pending, terrain) -> None:
    """Record this attacker's effective damage so later units don't overkill."""
    dmg = _eff_damage(u, tgt, terrain)
    tid = tgt.get("id", "")
    pending[tid] = pending.get(tid, 0) + dmg
    if u.get("type") == "Artillery":
        tc = HexCoord(int(tgt["q"]), int(tgt["r"]))
        splash = int(int(u.get("attack_power", 60)) * _SPLASH_RATIO)
        for e in enemies:
            if e is tgt:
                continue
            if grid.distance(tc, HexCoord(int(e["q"]), int(e["r"]))) == 1:
                eid = e.get("id", "")
                pending[eid] = pending.get(eid, 0) + splash


def _choose_attack_target(grid, here, ar, enemies, utype, pending, terrain):
    """Pick the best in-range target, skipping ones already lethally committed."""
    if ar <= 0 or not enemies:
        return None
    in_range = []
    for e in enemies:
        d = grid.distance(here, HexCoord(int(e["q"]), int(e["r"])))
        if 0 < d <= ar:
            remaining = int(e.get("hp", 100)) - pending.get(e.get("id", ""), 0)
            if remaining > 0:
                in_range.append((e, remaining))
    if not in_range:
        return None

    if utype == "Artillery":
        ART = 60
        def sscore(item):
            e, rem = item
            ec = HexCoord(int(e["q"]), int(e["r"]))
            sc = rem
            if rem <= ART:
                sc += 300                               # guaranteed primary kill
            for o, _ in in_range:
                if o is e:
                    continue
                if grid.distance(ec, HexCoord(int(o["q"]), int(o["r"]))) == 1:
                    orem = int(o.get("hp", 100)) - pending.get(o.get("id", ""), 0)
                    sc += max(orem, 0) // 2
                    if 0 < orem <= 30:
                        sc += 150                       # splash kill bonus
            return sc
        return max(in_range, key=sscore)[0]

    # Bombers love buildings (x4). Then enemy Artillery (50hp threat). Then weakest.
    if utype == "Bomber":
        blds = [it for it in in_range if it[0].get("type") in _BUILD_TYPES]
        if blds:
            return min(blds, key=lambda it: it[1])[0]
    arts = [it for it in in_range if it[0].get("type") == "Artillery"]
    if arts:
        return min(arts, key=lambda it: it[1])[0]
    return min(in_range, key=lambda it: it[1])[0]


def _nearest_hostile(grid, here, enemies):
    """Nearest hostile, biased to prefer enemy Bases (kill = elimination)."""
    if not enemies:
        return None
    def score(e):
        d = grid.distance(here, HexCoord(int(e["q"]), int(e["r"])))
        return d - (5 if e.get("type") == "Base" else 0)
    return min(enemies, key=score)


def _nearest_coord(grid, here, coords):
    if not coords:
        return None
    return min(coords, key=lambda c: grid.distance(here, c))


def _safest_step(grid, here, enemies, blocked, terrain):
    """One step to the lowest-threat adjacent tile (for shoot-and-scoot)."""
    best, best_threat = None, 10**9
    for nb in grid.neighbors(here):
        if (nb.q, nb.r) in blocked:
            continue
        threat = sum(
            1 for e in enemies
            if grid.distance(nb, HexCoord(int(e["q"]), int(e["r"]))) <= 2)
        if threat < best_threat:
            best_threat, best = threat, nb
    return best


def _best_step(grid, current, target, blocked, terrain):
    best, best_s = None, float("inf")
    cur_d = grid.distance(current, target)
    for nb in grid.neighbors(current):
        if (nb.q, nb.r) in blocked:
            continue
        d  = grid.distance(nb, target)
        tc = _terrain_cost(terrain, nb)
        s  = (d * 10 + tc) if d < cur_d else (1000 + d * 10 + tc)
        if s < best_s:
            best_s, best = s, nb
    return best


def _build_path(grid, here, target, occupied, used_dests, terrain, mr):
    """Greedy bounded path (O(mr*6) — fast enough for a big army within 10s)."""
    path = [here]
    current = here
    blocked = set(occupied) | set(used_dests)
    blocked.add((here.q, here.r))
    remaining = mr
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
