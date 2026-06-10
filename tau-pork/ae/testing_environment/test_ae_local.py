"""
test_ae_local.py — 6-agent arena: all strategies compete simultaneously.

Every episode runs all six configured strategies at once, with cyclic slot
rotation across episodes to cancel positional bias (slot 0 has a known
first-mover advantage in Bomberman). Seeds are randomised by default.
Parallelism is enabled by default (all CPU cores). A detailed text report is
printed to stdout and written to logs/arena_<timestamp>.txt.

────────────────────────────────────────────────────────────────────────────
QUICK START
────────────────────────────────────────────────────────────────────────────
    python test_ae_local.py                              # default lineup, random seeds
    python test_ae_local.py --agents f23,fall,gemini,old,new,newer
    python test_ae_local.py --rounds 30 --seed 42        # reproducible sweep
    python test_ae_local.py --workers 1                  # sequential (for AE_INSTRUMENT=1)
    python test_ae_local.py --log-out logs/my_run.txt    # custom log path

────────────────────────────────────────────────────────────────────────────
HOW TO SWAP AGENTS
────────────────────────────────────────────────────────────────────────────
  What to change           Where to edit
  ---------------------    -------------------------------------------------
  Which 6 compete          Edit DEFAULT_ARENA_AGENTS below, or pass --agents
  New strategy (fork)      1. Create ae_manager_<name>.py with class AEManager
                           2. Register it in bot_registry.py (import + make_bot
                              entry + add to BOT_KINDS)
                           3. Use the name in DEFAULT_ARENA_AGENTS or --agents
  V2 parametric variant    Add a StrategyConfig factory in strategy_config.py;
                           its key automatically appears in V2_BOT_KINDS and is
                           accepted by --agents
  Belief / POMDP state     scripts/belief_state.py  (imported by all managers;
                           fork to belief_state_old.py for old behaviour)

Example: pit v3 against f23 and older variants:
    python test_ae_local.py --agents v3,f23,fall,gemini,old,new
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone

from dotenv import load_dotenv
from tqdm import tqdm

from bot_registry import BOT_KINDS, V2_BOT_KINDS, make_bot, make_bot_v2

load_dotenv()
TEAM_TRACK = os.getenv("TEAM_TRACK")

NUM_ROUNDS = 500
MAX_SCORE  = 1000
NUM_AGENTS = 6

PHASE_EARLY_END = 50
PHASE_MID_END   = 100
PHASE_LATE_END  = 200
PHASE_NAMES     = ("early", "mid", "late")

# ── Default lineup ─────────────────────────────────────────────────────────────
# Edit this list to change which strategies play in the default arena run.
# Must be exactly NUM_AGENTS (6) unique, valid kind strings.
# DEFAULT_ARENA_AGENTS: list[str] = ["claudev4", "claudev4b", "claudev4c", "claudev4_oldbsm", "claudev4_oldbsm_b", "claudev4_oldbsm_c"]
DEFAULT_ARENA_AGENTS: list[str] = ["gemini", "defend", "opus", "gpt", "claudev3", "gptv2"]


# DEFAULT_ARENA_AGENTS: list[str] = ["fall", "gemini", "best", "f23", "lategame", "bestv3"]

# options: "newer", "fall", "f23", "bestv3", "defend", "lategame"

_VALID_KINDS: list[str] = list(dict.fromkeys(BOT_KINDS + V2_BOT_KINDS))  # deduped


def _make_bot_any(kind: str, num_teams: int = 6):
    if kind in V2_BOT_KINDS:
        return make_bot_v2(kind, num_teams)
    return make_bot(kind, num_teams)


def _slot_assignment(agents: list[str], episode_index: int, ep_seed: int | None = None) -> list[str]:
    """Return the per-slot kind assignment for this episode.

    Uses a seeded random permutation so that neighbor pairings vary across
    episodes (cyclic rotation keeps the same neighbors). Over many episodes
    every agent occupies every slot roughly equally.
    """
    perm = list(agents)
    rng = random.Random(ep_seed if ep_seed is not None else episode_index)
    rng.shuffle(perm)
    return perm


# ── Phase helpers ──────────────────────────────────────────────────────────────

def _cumulative_at(history: list[tuple[int, dict[str, float]]], move: int) -> dict[str, float]:
    """Return cumulative rewards at ``move`` (last snapshot with move <= target)."""
    best: dict[str, float] = {}
    for m, cum in history:
        if m <= move:
            best = cum
        else:
            break
    return best


def _phase_rewards(
    history: list[tuple[int, dict[str, float]]],
    agent_ids: list[str],
) -> dict[str, dict[str, float]]:
    """Split cumulative reward timeline into early / mid / late buckets."""
    c0   = _cumulative_at(history, 0)
    c50  = _cumulative_at(history, PHASE_EARLY_END)
    c100 = _cumulative_at(history, PHASE_MID_END)
    c200 = _cumulative_at(history, PHASE_LATE_END)

    out: dict[str, dict[str, float]] = {}
    for aid in agent_ids:
        out[aid] = {
            "early": c50.get(aid, 0.0)  - c0.get(aid, 0.0),
            "mid":   c100.get(aid, 0.0) - c50.get(aid, 0.0),
            "late":  c200.get(aid, 0.0) - c100.get(aid, 0.0),
        }
    return out


# ── Episode worker (module-level so ProcessPoolExecutor can pickle it) ─────────

def _run_episode(args: tuple) -> dict:
    """Run one full episode and return per-kind rewards plus episode metadata."""
    agents, episode_index, ep_seed, novice, grid_size, num_teams, num_iters = args

    from til_environment import bomberman_env
    from til_environment.config import default_config
    from bot_registry import make_bot, make_bot_v2, V2_BOT_KINDS

    def _make(kind: str, nt: int):
        if kind in V2_BOT_KINDS:
            return make_bot_v2(kind, nt)
        return make_bot(kind, nt)

    config = default_config()
    config.env.novice = novice
    if grid_size is not None:
        config.env.grid_size = grid_size
    if num_teams is not None:
        config.env.num_teams = num_teams
    if num_iters is not None:
        config.env.num_iters = num_iters

    nt = num_teams if num_teams is not None else 6
    env = bomberman_env.basic_env(env_wrappers=[], cfg=config)

    assignment_list = _slot_assignment(agents, episode_index, ep_seed)
    n = len(agents)
    assignment = {env.possible_agents[slot]: assignment_list[slot] for slot in range(n)}

    bots = {aid: _make(kind, nt) for aid, kind in assignment.items()}

    env.reset(seed=ep_seed)
    agent_ids = env.possible_agents[:]
    rewards: dict[str, float] = {a: 0.0 for a in agent_ids}
    reward_history: list[tuple[int, dict[str, float]]] = [(0, dict(rewards))]

    for agent in env.agent_iter():
        _obs, _r, termination, truncation, _info = env.last()
        for a in env.agents:
            rewards[a] += env.rewards[a]
        if termination or truncation:
            action = None
        else:
            action = bots[agent].ae(_obs)
        env.step(action)
        reward_history.append((env.num_moves, dict(rewards)))

    env.close()

    by_kind = {assignment[aid]: rewards[aid] for aid in agent_ids}
    phases_by_agent = _phase_rewards(reward_history, agent_ids)
    by_kind_phases = {
        assignment[aid]: phases_by_agent[aid]
        for aid in agent_ids
    }

    # Collect bomb-audit stats per kind (only from bots that support it).
    by_kind_audit: dict[str, dict] = {}
    for aid, bot in bots.items():
        kind = assignment[aid]
        if kind not in by_kind_audit and hasattr(bot, "get_audit_stats"):
            by_kind_audit[kind] = bot.get_audit_stats()

    return {
        "episode":    episode_index,
        "seed":       ep_seed,
        "rotation":   episode_index,
        "assignment": {aid: assignment[aid] for aid in agent_ids},  # agent_N → kind
        "rewards":    {aid: rewards[aid] for aid in agent_ids},
        "by_kind":    by_kind,  # kind → reward (unique kinds guaranteed by validation)
        "by_kind_phases": by_kind_phases,  # kind → {early, mid, late}
        "by_kind_audit":  by_kind_audit,  # kind → {bomb audit dict} (only if bot has get_audit_stats)
        "final_move": reward_history[-1][0] if reward_history else 0,
    }


# ── Aggregation ────────────────────────────────────────────────────────────────

def _aggregate(episodes: list[dict], agents: list[str]) -> dict:
    n_ep = len(episodes)
    n_slots = len(agents)

    totals: dict[str, float] = {k: 0.0 for k in agents}
    wins:   dict[str, int]   = {k: 0   for k in agents}
    top3:   dict[str, int]   = {k: 0   for k in agents}
    per_slot: dict[str, dict[int, list[float]]] = {k: defaultdict(list) for k in agents}
    h2h: dict[str, dict[str, list[float]]] = {a: {b: [] for b in agents} for a in agents}
    phase_totals: dict[str, dict[str, float]] = {
        k: {p: 0.0 for p in PHASE_NAMES} for k in agents
    }
    phase_wins: dict[str, dict[str, int]] = {
        k: {p: 0 for p in PHASE_NAMES} for k in agents
    }

    # Bomb audit aggregation (only for bots that report stats).
    audit_totals: dict[str, dict[str, int]] = {
        k: {"total_steps": 0, "bomb_sightings": 0, "damage_count": 0,
            "damage_from_known": 0, "damage_from_unknown": 0,
            "steps_in_known_blast": 0}
        for k in agents
    }

    for ep in episodes:
        bk = ep["by_kind"]
        asgn = ep["assignment"]  # agent_id → kind
        bk_phases = ep.get("by_kind_phases", {})

        ranked = sorted(bk.items(), key=lambda x: x[1], reverse=True)
        best   = ranked[0][1]

        for k, r in bk.items():
            totals[k] += r

        for i, (k, r) in enumerate(ranked):
            if r == best:
                wins[k] += 1
            if i < 3:
                top3[k] += 1

        for aid, kind in asgn.items():
            slot = int(aid.split("_")[1])
            per_slot[kind][slot].append(bk[kind])

        for ka, ra in bk.items():
            for kb, rb in bk.items():
                if ka != kb:
                    h2h[ka][kb].append(ra - rb)

        for phase in PHASE_NAMES:
            phase_scores = {k: bk_phases.get(k, {}).get(phase, 0.0) for k in agents}
            phase_best = max(phase_scores.values()) if phase_scores else 0.0
            for k, r in phase_scores.items():
                phase_totals[k][phase] += r
                if r == phase_best:
                    phase_wins[k][phase] += 1

        # Accumulate bomb audit stats.
        bk_audit = ep.get("by_kind_audit", {})
        for k, aud in bk_audit.items():
            for field in audit_totals[k]:
                audit_totals[k][field] += aud.get(field, 0)

    stats: dict[str, dict] = {}
    for k in agents:
        total = totals[k]
        mean  = total / n_ep if n_ep else 0.0
        slot_means = {
            s: sum(v) / len(v) if v else 0.0
            for s, v in per_slot[k].items()
        }
        phase_stats = {}
        for phase in PHASE_NAMES:
            pt = phase_totals[k][phase]
            pm = pt / n_ep if n_ep else 0.0
            phase_stats[phase] = {
                "total":    round(pt, 1),
                "mean":     round(pm, 2),
                "share_pct": round(pt / total * 100, 1) if total else 0.0,
                "wins":     phase_wins[k][phase],
                "win_pct":  round(phase_wins[k][phase] / n_ep * 100, 1) if n_ep else 0.0,
            }
        stats[k] = {
            "total":      round(total, 1),
            "mean":       round(mean, 2),
            "mean_score": round(mean / MAX_SCORE, 4),
            "wins":       wins[k],
            "win_pct":    round(wins[k] / n_ep * 100, 1) if n_ep else 0.0,
            "top3":       top3[k],
            "top3_pct":   round(top3[k] / n_ep * 100, 1) if n_ep else 0.0,
            "per_slot":   slot_means,
            "phases":     phase_stats,
        }

    return {
        "n_ep":    n_ep,
        "n_slots": n_slots,
        "agents":  agents,
        "stats":   stats,
        "h2h":     h2h,
        "audit":   audit_totals,
    }


# ── Report builder ─────────────────────────────────────────────────────────────

def _build_report(
    agg: dict,
    episodes: list[dict],
    agents: list[str],
    rounds: int,
    seed: int | None,
    workers: int,
    novice: bool,
    grid_size: int | None,
    num_teams: int | None,
    num_iters: int | None,
    ts: str,
) -> str:
    lines: list[str] = []

    def ln(s: str = "") -> None:
        lines.append(s)

    w = 76
    stats   = agg["stats"]
    n_slots = agg["n_slots"]
    h2h     = agg["h2h"]
    ranked  = sorted(agents, key=lambda k: (stats[k]["mean"], stats[k]["wins"]), reverse=True)

    # ── Header ────────────────────────────────────────────────────────────────
    ln("=" * w)
    ln("  6-AGENT ARENA RESULTS")
    ln(f"  {ts}")
    ln("=" * w)
    ln(f"  agents  : {', '.join(agents)}")
    ln(f"  rounds  : {rounds}")
    ln(f"  seed    : {'random (per-episode)' if seed is None else f'base={seed} (episode i -> seed+i)'}")
    ln(f"  workers : {workers}")
    ln(f"  novice  : {novice}")
    if grid_size is not None:
        ln(f"  grid    : {grid_size}")
    if num_teams is not None:
        ln(f"  teams   : {num_teams}")
    if num_iters is not None:
        ln(f"  iters   : {num_iters}")
    ln()

    # ── Overall ranking ────────────────────────────────────────────────────────
    ln("=" * w)
    ln(f"  OVERALL RANKING  ({rounds} episodes, random slot permutation)")
    ln("=" * w)
    ln(f"  {'Rank':<5} {'Agent':<10} {'Total':>10} {'Mean/ep':>9} {'Score':>7}"
       f" {'Wins':>5} {'Win%':>6} {'Top3':>5} {'Top3%':>7}")
    ln(f"  {'-'*70}")
    for rank, k in enumerate(ranked, 1):
        s = stats[k]
        ln(
            f"  {rank:<5} {k:<10} {s['total']:>10.1f} {s['mean']:>9.2f}"
            f" {s['mean_score']:>7.4f} {s['wins']:>5} {s['win_pct']:>5.1f}%"
            f" {s['top3']:>5} {s['top3_pct']:>6.1f}%"
        )
    ln()

    # ── Early / mid / late game ────────────────────────────────────────────────
    ln("=" * w)
    ln(
        f"  GAME-PHASE ANALYSIS  "
        f"(early: moves 0-{PHASE_EARLY_END}, "
        f"mid: {PHASE_EARLY_END}-{PHASE_MID_END}, "
        f"late: {PHASE_MID_END}-{PHASE_LATE_END})"
    )
    ln("=" * w)
    ln(
        f"  {'Agent':<10} {'Phase':<6} {'Mean/ep':>9} {'Total':>10}"
        f" {'Share%':>7} {'PhaseWins':>10} {'Win%':>6}"
    )
    ln(f"  {'-'*66}")
    for k in ranked:
        for phase in PHASE_NAMES:
            ps = stats[k]["phases"][phase]
            ln(
                f"  {k:<10} {phase:<6} {ps['mean']:>9.2f} {ps['total']:>10.1f}"
                f" {ps['share_pct']:>6.1f}% {ps['wins']:>10} {ps['win_pct']:>5.1f}%"
            )
        ln()
    ln()

    # ── Per-slot breakdown ─────────────────────────────────────────────────────
    ln("=" * w)
    ln("  PER-SLOT MEAN REWARD  (rotation fairness check -- should be roughly even)")
    ln("=" * w)
    slot_header = f"  {'Agent':<10}" + "".join(f"  {'slot_'+str(s):>7}" for s in range(n_slots))
    ln(slot_header)
    ln(f"  {'-'*66}")
    for k in ranked:
        row = f"  {k:<10}"
        for s in range(n_slots):
            val = stats[k]["per_slot"].get(s, float("nan"))
            row += f"  {val:>7.1f}" if val == val else f"  {'n/a':>7}"
        ln(row)
    ln()

    # ── Head-to-head matrix ────────────────────────────────────────────────────
    col_w = 9
    row_w = 10

    ln("=" * w)
    ln("  HEAD-TO-HEAD  (row beats column: W/L tag and mean reward delta)")
    ln("=" * w)
    ln(f"  {'':>{row_w}}" + "".join(f"  {k:>{col_w}}" for k in ranked))
    ln(f"  {'-'*(row_w + (col_w + 2) * n_slots + 2)}")

    for ka in ranked:
        row = f"  {ka:>{row_w}}"
        for kb in ranked:
            if ka == kb:
                row += f"  {'---':>{col_w}}"
            else:
                deltas = h2h[ka][kb]
                if deltas:
                    mean_d  = sum(deltas) / len(deltas)
                    w_cnt   = sum(1 for d in deltas if d > 0)
                    l_cnt   = sum(1 for d in deltas if d < 0)
                    tag     = "W" if w_cnt > l_cnt else ("L" if l_cnt > w_cnt else "D")
                    cell    = f"{tag}{mean_d:+.0f}"
                else:
                    cell = "?"
                row += f"  {cell:>{col_w}}"
        ln(row)
    ln()

    # ── Bomb audit ───────────────────────────────────────────────────────────────
    aud = agg.get("audit", {})
    if aud and any(sum(v.values()) > 0 for v in aud.values()):
        ln("=" * w)
        ln("  BOMB TRACKING AUDIT")
        ln("=" * w)
        ln(f"  {'Agent':<10} {'Steps':>8} {'Sightings':>10} {'Damage':>8} "
           f"{'Known%':>8} {'Unk%':>8} {'InBlast':>8} {'HitRate':>9}")
        ln(f"  {'-'*72}")
        for k in ranked:
            a = aud.get(k, {})
            total_steps = a.get("total_steps", 0)
            sightings = a.get("bomb_sightings", 0)
            damage = a.get("damage_count", 0)
            d_known = a.get("damage_from_known", 0)
            d_unknown = a.get("damage_from_unknown", 0)
            in_blast = a.get("steps_in_known_blast", 0)
            known_pct = f"{d_known/max(damage,1)*100:.1f}%" if damage > 0 else "-"
            unk_pct = f"{d_unknown/max(damage,1)*100:.1f}%" if damage > 0 else "-"
            hit_rate = f"{d_known/max(in_blast,1)*100:.1f}%" if in_blast > 0 else "-"
            ln(f"  {k:<10} {total_steps:>8} {sightings:>10} {damage:>8} "
               f"{known_pct:>8} {unk_pct:>8} {in_blast:>8} {hit_rate:>9}")
        ln()

    # ── Per-episode detail ─────────────────────────────────────────────────────
    ln("=" * w)
    ln("  PER-EPISODE DETAIL")
    ln("=" * w)

    ep_col   = max(3, len(str(rounds - 1)))
    seed_col = 10
    rot_col  = 4
    kind_col = max(7, max(len(k) for k in agents))

    hdr = (
        f"  {'ep':>{ep_col}}  {'seed':>{seed_col}}  {'rot':>{rot_col}}"
        + "".join(f"  {k:>{kind_col}}" for k in agents)
        + f"  {'winner':<{kind_col}}"
    )
    ln(hdr)
    ln(f"  {'-'*(ep_col + seed_col + rot_col + kind_col * (len(agents) + 1) + 2 * (len(agents) + 4))}")

    for ep in sorted(episodes, key=lambda e: e["episode"]):
        bk      = ep["by_kind"]
        winner  = max(bk, key=lambda k: bk[k])
        seed_str = str(ep["seed"]) if ep["seed"] is not None else "random"
        row = (
            f"  {ep['episode']:>{ep_col}}  {seed_str:>{seed_col}}  {ep['rotation']:>{rot_col}}"
            + "".join(f"  {bk.get(k, 0.0):>{kind_col}.1f}" for k in agents)
            + f"  {winner:<{kind_col}}"
        )
        ln(row)
    ln()

    return "\n".join(lines)


# ── Main ───────────────────────────────────────────────────────────────────────

def main(
    agents: list[str],
    seed: int | None,
    rounds: int,
    novice: bool,
    grid_size: int | None,
    num_teams: int | None,
    num_iters: int | None,
    workers: int,
    log_out: str | None,
) -> None:
    if workers > 1 and os.environ.get("AE_INSTRUMENT") == "1":
        print(
            "WARNING: AE_INSTRUMENT=1 with multiple workers will interleave writes "
            "from separate processes. Set --workers 1 for instrumentation runs.",
            file=sys.stderr,
        )

    ts      = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ts_file = ts.replace(":", "").replace("-", "")
    seed_str = "random" if seed is None else f"base={seed}"
    print(f"Arena: {', '.join(agents)}")
    print(f"rounds={rounds}  seed={seed_str}  workers={workers}  novice={novice}")

    def _ep_seed(i: int) -> int | None:
        return random.randint(0, 2**31 - 1) if seed is None else seed + i

    tasks = [
        (agents, i, _ep_seed(i), novice, grid_size, num_teams, num_iters)
        for i in range(rounds)
    ]

    episodes: list[dict] = []

    if workers == 1:
        for task in tqdm(tasks, desc="episodes"):
            episodes.append(_run_episode(task))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_run_episode, t): i for i, t in enumerate(tasks)}
            for fut in tqdm(as_completed(futures), total=rounds, desc="episodes"):
                episodes.append(fut.result())

    if not episodes:
        return

    agg    = _aggregate(episodes, agents)
    report = _build_report(
        agg, episodes, agents, rounds, seed, workers, novice,
        grid_size, num_teams, num_iters, ts,
    )

    print()
    print(report)

    out_path = log_out or f"logs/arena_{ts_file}.txt"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Log written to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="6-agent arena: all strategies compete in every episode.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--agents",
        default=",".join(DEFAULT_ARENA_AGENTS),
        help=(
            f"Comma-separated list of exactly {NUM_AGENTS} unique strategy kinds "
            f"(default: {','.join(DEFAULT_ARENA_AGENTS)}). "
            f"Valid: {', '.join(_VALID_KINDS)}"
        ),
    )
    parser.add_argument(
        "--novice",
        action="store_true",
        help="Force novice (fixed) map.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Base seed; episode i uses seed+i. Omit for fully random seeds.",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=NUM_ROUNDS,
        help=f"Number of episodes (default {NUM_ROUNDS}).",
    )
    parser.add_argument("--grid",  type=int, default=None, help="Grid size override.")
    parser.add_argument("--teams", type=int, default=None, help="Number of teams override.")
    parser.add_argument("--iters", type=int, default=None, help="Max steps per episode override.")
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count(),
        help="Parallel worker processes (default: CPU count). Use 1 for sequential.",
    )
    parser.add_argument(
        "--log-out",
        default=None,
        help="Path for the text report (default: logs/arena_<timestamp>.txt).",
    )
    args = parser.parse_args()

    is_novice = args.novice or (TEAM_TRACK == "novice")

    parsed_agents = [a.strip() for a in args.agents.split(",") if a.strip()]
    if len(parsed_agents) != NUM_AGENTS:
        sys.exit(
            f"--agents must contain exactly {NUM_AGENTS} kinds, "
            f"got {len(parsed_agents)}: {parsed_agents}"
        )
    if len(set(parsed_agents)) != NUM_AGENTS:
        sys.exit(f"--agents must contain unique kinds, duplicates found: {parsed_agents}")
    for k in parsed_agents:
        if k not in _VALID_KINDS:
            sys.exit(f"Unknown agent kind: {k!r}. Valid: {', '.join(_VALID_KINDS)}")

    main(
        agents=parsed_agents,
        seed=args.seed,
        rounds=args.rounds,
        novice=is_novice,
        grid_size=args.grid,
        num_teams=args.teams,
        num_iters=args.iters,
        workers=args.workers,
        log_out=args.log_out,
    )
