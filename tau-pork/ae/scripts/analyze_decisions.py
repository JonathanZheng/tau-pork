#!/usr/bin/env python3.12
"""Offline analysis of AEManager decision logs (logs/decisions.jsonl).

Produces two things from the observe-only instrumentation written by
AEManager (enable with AE_INSTRUMENT=1):

1. An **inefficiency report** — where the heuristic wastes turns or walks into
   danger: idle-with-bombs runs, stalls/spins, walking-into-blast, frozen time,
   per-option time/outcome breakdown. This tells us which macro decision a
   hierarchical manager should target.
2. A **training dataset** (CSV) of (features, option, proxy-outcome) rows, with
   per-step outcomes derived by joining each record to the next one for the
   same agent instance (`id`). Suitable for a contextual-bandit / PPO-manager
   over the macro sub-goal.

Usage:
    python3.12 -m scripts.analyze_decisions               # report only
    python3.12 -m scripts.analyze_decisions --csv out.csv # + write dataset
    python3.12 -m scripts.analyze_decisions --log logs/decisions.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict


def load(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def cheb(a, b) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def split_episodes(traj: list[dict]) -> list[list[dict]]:
    """One agent instance is reused across episodes (same `id`), with `step`
    resetting to 0 each episode. Split into per-episode segments wherever step
    does not strictly increase, so outcome joins never cross an episode reset."""
    episodes: list[list[dict]] = []
    cur: list[dict] = []
    prev_step = None
    for r in traj:
        if prev_step is not None and r["step"] <= prev_step:
            episodes.append(cur)
            cur = []
        cur.append(r)
        prev_step = r["step"]
    if cur:
        episodes.append(cur)
    return episodes


def add_outcomes(rows: list[dict]) -> list[dict]:
    """Attach per-step proxy outcomes by joining each record to the next one in
    the SAME episode (segmented by step-reset). The terminal record of each
    episode gets None deltas."""
    by_agent: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_agent[r["id"]].append(r)
    out = []
    for traj in by_agent.values():
        # Preserve original write order, then segment by episode.
        for ep in split_episodes(traj):
          for i, r in enumerate(ep):
            nxt = ep[i + 1] if i + 1 < len(ep) else None
            r = dict(r)
            if nxt is not None:
                pos = (r["pos_x"], r["pos_y"])
                npos = (nxt["pos_x"], nxt["pos_y"])
                r["moved"] = int(pos != npos)
                r["hp_delta"] = round(nxt["hp"] - r["hp"], 3)
                r["bombs_delta"] = nxt["bombs"] - r["bombs"]
                r["entered_blast"] = int(
                    r["in_blast_now"] == 0 and nxt["in_blast_now"] == 1
                )
                if r.get("target"):
                    tgt = tuple(r["target"])
                    r["progress"] = cheb(pos, tgt) - cheb(npos, tgt)
                else:
                    r["progress"] = None
            else:
                r["moved"] = None
                r["hp_delta"] = None
                r["bombs_delta"] = None
                r["entered_blast"] = None
                r["progress"] = None
            out.append(r)
    return out


def longest_run(flags: list[bool]) -> int:
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def report(rows: list[dict]) -> None:
    n = len(rows)
    agents = {r["id"] for r in rows}
    print(f"{'='*70}\nDECISION ANALYSIS  ({n} records, {len(agents)} agent-trajectories)\n{'='*70}")

    # ── Option distribution + outcome per option ─────────────────────────────
    opt = Counter(r["option"] for r in rows)
    print("\nOPTION (macro sub-goal) distribution & outcomes:")
    print(f"  {'option':14} {'count':>6} {'%':>5} {'moved%':>7} {'avg_hpΔ':>8} {'avg_prog':>9}")
    for o, c in opt.most_common():
        rs = [r for r in rows if r["option"] == o]
        mv = [r["moved"] for r in rs if r["moved"] is not None]
        hp = [r["hp_delta"] for r in rs if r["hp_delta"] is not None]
        pg = [r["progress"] for r in rs if r["progress"] is not None]
        moved_pct = f"{100*sum(mv)/len(mv):.0f}%" if mv else "-"
        avg_hp = f"{statistics.mean(hp):+.2f}" if hp else "-"
        avg_pg = f"{statistics.mean(pg):+.2f}" if pg else "-"
        print(f"  {o:14} {c:6d} {100*c/n:4.0f}% {moved_pct:>7} {avg_hp:>8} {avg_pg:>9}")

    # ── Inefficiency tallies ─────────────────────────────────────────────────
    print("\nINEFFICIENCIES:")
    idle = [r for r in rows if r["option"] == "idle"]
    idle_armed = [r for r in idle if r["bombs"] > 0]
    print(f"  idle steps:               {len(idle):5d} ({100*len(idle)/n:.1f}%)  "
          f"of which armed (bombs>0): {len(idle_armed)}")

    stuck = [r for r in rows if r.get("stuck")]
    frozen = [r for r in rows if r.get("frozen", 0) > 0]
    print(f"  stuck-flagged steps:      {len(stuck):5d} ({100*len(stuck)/n:.1f}%)")
    print(f"  frozen steps:             {len(frozen):5d} ({100*len(frozen)/n:.1f}%)")

    in_blast = [r for r in rows if r.get("in_blast_now")]
    entered = [r for r in rows if r.get("entered_blast")]
    print(f"  steps standing in blast:  {len(in_blast):5d} ({100*len(in_blast)/n:.1f}%)")
    print(f"  steps WALKING into blast: {len(entered):5d}  <-- safety/dodge failures")
    dmg = [r["hp_delta"] for r in rows if r.get("hp_delta") is not None and r["hp_delta"] < 0]
    print(f"  damage-taking steps:      {len(dmg):5d}  total hp lost: {sum(dmg):.1f}")

    # Per-agent longest idle / stall runs (the freeze signal).
    print("\n  per-agent longest IDLE run & total idle (armed):")
    by_agent: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_agent[r["id"]].append(r)
    for aid, traj in by_agent.items():
        traj.sort(key=lambda r: r["step"])
        idle_flags = [t["option"] == "idle" for t in traj]
        armed_idle = sum(1 for t in traj if t["option"] == "idle" and t["bombs"] > 0)
        print(f"    {aid[:18]:18}  longest_idle_run={longest_run(idle_flags):3d}  "
              f"armed_idle_total={armed_idle:3d}")

    # ── No-progress-while-moving: turning/positioning waste ──────────────────
    move_opts = {"attack_base", "farm_mission", "farm_resource", "explore",
                 "defend_home", "hunt_enemy"}
    moving = [r for r in rows if r["option"] in move_opts and r["moved"] is not None]
    if moving:
        # Exclude PLACE_BOMB (action=5): planting a bomb is productive, not
        # movement waste, so it shouldn't inflate the non-relocating count.
        no_prog = sum(1 for r in moving if r["moved"] == 0 and r["action"] != 5)
        print(f"\n  movement-intent steps that didn't relocate (excl. PLACE_BOMB): "
              f"{no_prog}/{len(moving)} ({100*no_prog/len(moving):.0f}%) "
              f"(turning/blocked overhead)")

    # ── Excess stationary: pure waste (>1 step at a cell w/ move intent). ─────
    # Only 1 turn is ever needed before moving, so any extra in-place step is
    # waste. Split turn-waste vs bomb-dump so movement fixes target the former.
    by_ep: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_ep[r["id"]].append(r)
    total_move = excess = excess_turn = excess_bomb = 0
    for traj in by_ep.values():
        for ep in split_episodes(traj):
            total_move += sum(1 for r in ep if r["option"] in move_opts)
            i = 0
            while i < len(ep):
                j = i
                while (j + 1 < len(ep)
                       and (ep[j+1]["pos_x"], ep[j+1]["pos_y"])
                       == (ep[i]["pos_x"], ep[i]["pos_y"])):
                    j += 1
                nonmove = j - i
                if ep[i]["option"] in move_opts and nonmove >= 2:
                    for k in range(i + 1, j):      # excess in-place steps
                        excess += 1
                        if ep[k]["action"] in (2, 3):
                            excess_turn += 1
                        elif ep[k]["action"] == 5:
                            excess_bomb += 1
                i = j + 1 if j > i else i + 1
    if total_move:
        print(f"  EXCESS stationary (>1 step/cell, pure waste): {excess} "
              f"({100*excess/total_move:.1f}% of moves)  "
              f"[turn={excess_turn} bomb={excess_bomb}]")


def write_csv(rows: list[dict], path: str) -> None:
    # Stable column order: identity, label, then features, then outcomes.
    feature_cols = [
        "step", "pos_x", "pos_y", "dir", "bombs", "frozen", "hp", "stuck",
        "n_enemy_bases", "base_dist", "base_dx", "base_dy", "target_base_hits",
        "n_enemies", "enemy_dist", "n_enemy_bombs", "min_bomb_ticks",
        "n_bombs_near", "in_blast_now", "home_dist", "n_danger_cells",
        "enemies_on_danger", "missions_near", "resources_near", "explore_frac",
        "defend_mode",
    ]
    outcome_cols = ["moved", "hp_delta", "bombs_delta", "entered_blast", "progress"]
    cols = ["id", "option", "phase", "action"] + feature_cols + outcome_cols
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\nWrote training dataset: {path}  ({len(rows)} rows, {len(cols)} cols)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default="logs/decisions.jsonl",
                    help="JSONL decision log from AE_INSTRUMENT=1 runs.")
    ap.add_argument("--csv", default=None,
                    help="Optional path to write the (features,option,outcome) dataset.")
    args = ap.parse_args()

    rows = load(args.log)
    if not rows:
        print(f"No records in {args.log}. Run with AE_INSTRUMENT=1 first.")
        return
    rows = add_outcomes(rows)
    report(rows)
    if args.csv:
        write_csv(rows, args.csv)


if __name__ == "__main__":
    main()
