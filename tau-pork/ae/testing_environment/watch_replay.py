"""
watch_replay.py — record one annotated episode to an mp4.

Runs a single episode of the 6-bot arena and saves a replay where every frame
has a legend banner naming each bot (slot → kind string) in its team colour.

Usage
-----
    python watch_replay.py                               # default lineup, random seed
    python watch_replay.py --agents bestv3,f23,fall,gemini,old,new
    python watch_replay.py --seed 42 --out replays/custom.mp4
    python watch_replay.py --fps 6 --novice

The output file defaults to replays/watch_<timestamp>.mp4 (created automatically).
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bot_registry import BOT_KINDS, V2_BOT_KINDS, make_bot, make_bot_v2

# ── CLI ────────────────────────────────────────────────────────────────────────

_ALL_KINDS = list(dict.fromkeys(BOT_KINDS + V2_BOT_KINDS)) 
# _DEFAULT   = ["claude", "best", "gemini", "claudev1", "lategame", "defend"]
_DEFAULT   = ["best", "lategame", "gemini", "claudev3", "claudev2", "claudev1",]


# ── Team colours matching renderer.py ─────────────────────────────────────────
_PALETTE = [
    (0, 120, 255),   # team 0 — blue
    (255, 60, 60),   # team 1 — red
    (60, 200, 60),   # team 2 — green
    (255, 200, 0),   # team 3 — yellow
]
_GOLDEN = 0.618033988749895


def _team_color(team: int) -> tuple[int, int, int]:
    if team < len(_PALETTE):
        return _PALETTE[team]
    import colorsys
    hue = ((team - len(_PALETTE)) * _GOLDEN + 0.45) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.80, 0.85)
    return (int(r * 255), int(g * 255), int(b * 255))


# ── Legend rendering ───────────────────────────────────────────────────────────
_LEGEND_HEIGHT = 40
_SWATCH_SIZE   = 16
_PADDING       = 8
_FONT_SIZE     = 14

_STATS_PANEL_W = 220
_STATS_ROW_H   = 18
_STATS_PAD     = 6
_STATS_FONT_SZ = 11


def _load_font(size: int = _FONT_SIZE) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("DejaVuSans-Bold.ttf", "arial.ttf", "Arial.ttf", "freesansbold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except (OSError, IOError):
            pass
    return ImageFont.load_default()


_FONT       = _load_font()
_STATS_FONT = _load_font(_STATS_FONT_SZ)


def _add_legend(
    frame: np.ndarray,
    assignment: dict[str, str],   # agent_id → kind
    num_agents: int = 6,
) -> np.ndarray:
    """Return a new frame (H + legend_height, W, 3) with a bot-name banner."""
    h, w = frame.shape[:2]
    banner = Image.new("RGB", (w, _LEGEND_HEIGHT), color=(30, 30, 30))
    draw   = ImageDraw.Draw(banner)

    cell_w   = w // num_agents
    agent_ids = sorted(assignment.keys())

    for i, aid in enumerate(agent_ids):
        kind  = assignment.get(aid, "?")
        team  = int(aid.split("_")[1])   # agent_N → team N (6-team match)
        color = _team_color(team)

        cx = i * cell_w
        # colour swatch
        draw.rectangle(
            [cx + _PADDING, (_LEGEND_HEIGHT - _SWATCH_SIZE) // 2,
             cx + _PADDING + _SWATCH_SIZE, (_LEGEND_HEIGHT + _SWATCH_SIZE) // 2],
            fill=color,
        )
        label = f"{aid[-1]}: {kind}"
        draw.text(
            (cx + _PADDING + _SWATCH_SIZE + 4, (_LEGEND_HEIGHT - _FONT_SIZE) // 2 - 1),
            label,
            fill=(240, 240, 240),
            font=_FONT,
        )

    banner_arr = np.array(banner)
    return np.concatenate([frame, banner_arr], axis=0)


def _add_stats_panel(
    frame: np.ndarray,
    stats: dict,       # agent_id → {bombs, resources, points}
    assignment: dict,  # agent_id → kind
) -> np.ndarray:
    """Append a stats sidebar to the RIGHT of the frame (never overlaps the map)."""
    h = frame.shape[0]
    panel = Image.new("RGB", (_STATS_PANEL_W, h), color=(18, 18, 28))
    draw  = ImageDraw.Draw(panel)

    y = _STATS_PAD
    draw.text((_STATS_PAD, y), "Live Stats", fill=(200, 200, 200), font=_FONT)
    y += 20

    col_x = [_STATS_PAD, 80, 120, 162]
    for cx, hdr in zip(col_x, ["Agent", "Bombs", "Res", "Pts"]):
        draw.text((cx, y), hdr, fill=(160, 160, 160), font=_STATS_FONT)
    y += _STATS_ROW_H - 2
    draw.line([(_STATS_PAD, y), (_STATS_PANEL_W - _STATS_PAD, y)], fill=(70, 70, 90))
    y += 4

    for aid in sorted(stats.keys()):
        s     = stats[aid]
        team  = int(aid.split("_")[1])
        color = _team_color(team)
        kind  = assignment.get(aid, "?")[:5]
        label = f"{aid[-1]}:{kind}"
        draw.text((col_x[0], y), label,                   fill=color,           font=_STATS_FONT)
        draw.text((col_x[1], y), str(s["bombs"]),          fill=(220, 220, 220), font=_STATS_FONT)
        draw.text((col_x[2], y), f"{s['resources']:.0f}",  fill=(220, 220, 220), font=_STATS_FONT)
        draw.text((col_x[3], y), f"{s['points']:.0f}",     fill=(220, 220, 220), font=_STATS_FONT)
        y += _STATS_ROW_H

    return np.concatenate([frame, np.array(panel)], axis=1)


# ── Episode runner ─────────────────────────────────────────────────────────────

def _make(kind: str, num_teams: int = 6):
    if kind in V2_BOT_KINDS:
        return make_bot_v2(kind, num_teams)
    return make_bot(kind, num_teams)


def run_episode(
    agents: list[str],
    seed: int,
    novice: bool,
    fps: int,
    out_path: Path,
    grid_size: int | None = None,
    num_iters: int | None = None,
) -> None:
    from til_environment import bomberman_env
    from til_environment.config import default_config

    cfg = default_config()
    cfg.env.novice = novice
    cfg.env.render_mode = "rgb_array"
    if grid_size is not None:
        cfg.env.grid_size = grid_size
    if num_iters is not None:
        cfg.env.num_iters = num_iters

    # Write raw frames to a temp dir; we'll annotate and re-encode ourselves.
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg.renderer.replay_dir = tmpdir
        cfg.renderer.render_fps = fps

        env = bomberman_env.basic_env(env_wrappers=[], cfg=cfg)

        n = len(agents)
        # slot rotation offset = 0 for a single watch episode
        assignment_list = agents[:]
        assignment = {env.possible_agents[slot]: assignment_list[slot] for slot in range(n)}
        bots = {aid: _make(kind, n) for aid, kind in assignment.items()}

        print(f"Seed: {seed}")
        for aid, kind in sorted(assignment.items()):
            color = _team_color(int(aid.split("_")[1]))
            print(f"  {aid} → {kind}  (color RGB{color})")

        # frame_stats[i] holds per-agent stats for video frame i.
        # Frame 0 is rendered on reset (initial state), so seed it with zeros.
        _zero = {a: {"bombs": 0, "resources": 0.0, "points": 0.0} for a in env.possible_agents}
        frame_stats: list[dict] = [_zero]

        env.reset(seed=seed)
        rewards: dict[str, float] = {a: 0.0 for a in env.possible_agents}
        _prev_moves = 0

        for agent in env.agent_iter():
            obs, _r, term, trunc, _info = env.last()
            for a in env.agents:
                rewards[a] += env.rewards[a]
            if term or trunc:
                action = None
            else:
                action = bots[agent].ae(obs)
            env.step(action)

            # Detect end-of-round by num_moves incrementing
            try:
                _cur_moves = env.num_moves
            except AttributeError:
                _cur_moves = _prev_moves

            if _cur_moves > _prev_moves:
                _prev_moves = _cur_moves
                snap: dict = {}
                for a in env.possible_agents:
                    try:
                        info = env.infos.get(a, {})
                    except Exception:
                        info = {}
                    snap[a] = {
                        "bombs":     int(info.get("team_bombs", 0)),
                        "resources": float(info.get("team_resources", 0.0)),
                        "points":    float(rewards.get(a, 0.0)),
                    }
                frame_stats.append(snap)

                # ── real-time stdout log ────────────────────────────────────
                parts = "  ".join(
                    f"{a[-1]}({assignment[a][:4]})"
                    f" b={snap[a]['bombs']}"
                    f" r={snap[a]['resources']:.0f}"
                    f" p={snap[a]['points']:.0f}"
                    for a in sorted(snap)
                )
                print(f"  step {_cur_moves:3d} | {parts}", flush=True)

        env.close()

        # Find the raw mp4 written by the renderer
        raw_files = list(Path(tmpdir).glob("*.mp4"))
        if not raw_files:
            print("ERROR: renderer did not produce an mp4 — check replay_dir setup.", file=sys.stderr)
            return

        raw_path = raw_files[0]
        print(f"\nRaw replay recorded ({raw_path.stat().st_size // 1024} KB), annotating…")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        reader = imageio.get_reader(str(raw_path), "ffmpeg")
        meta   = reader.get_meta_data()
        actual_fps = meta.get("fps", fps)

        with imageio.get_writer(str(out_path), fps=actual_fps, codec="libx264", quality=7) as writer:
            for frame_idx, frame in enumerate(reader):
                snap = frame_stats[min(frame_idx, len(frame_stats) - 1)]
                # stats panel on the right (never blocks the map)
                wider    = _add_stats_panel(frame, snap, assignment)
                # legend banner below the combined frame
                annotated = _add_legend(wider, assignment, num_agents=n)
                writer.append_data(annotated)
        reader.close()

    # Print final scores
    ranked = sorted(rewards.items(), key=lambda x: x[1], reverse=True)
    print("\nFinal scores:")
    for aid, r in ranked:
        print(f"  {aid} ({assignment[aid]}): {r:.1f}")
    print(f"\nReplay saved → {out_path}")





def main() -> None:
    parser = argparse.ArgumentParser(
        description="Record one annotated Bomberman episode to mp4.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--agents",
        default=",".join(_DEFAULT),
        help=(
            "Comma-separated list of exactly 6 unique bot kinds "
            f"(default: {','.join(_DEFAULT)}). "
            f"Valid: {', '.join(_ALL_KINDS)}"
        ),
    )
    parser.add_argument("--seed",   type=int, default=None, help="Episode seed (random if omitted).")
    parser.add_argument("--fps",    type=int, default=8,    help="Replay frame rate (default 8).")
    parser.add_argument("--out",    default=None,           help="Output mp4 path.")
    parser.add_argument("--novice", action="store_true",    help="Use fixed novice map.")
    parser.add_argument("--grid",   type=int, default=None, help="Grid size override.")
    parser.add_argument("--iters",  type=int, default=None, help="Max steps override.")
    args = parser.parse_args()

    kinds = [k.strip() for k in args.agents.split(",") if k.strip()]
    if len(kinds) != 6:
        sys.exit(f"Need exactly 6 bot kinds, got {len(kinds)}: {kinds}")
    # if len(set(kinds)) != 6:
    #     sys.exit(f"Bot kinds must be unique, got duplicates: {kinds}")
    for k in kinds:
        if k not in _ALL_KINDS:
            sys.exit(f"Unknown bot kind: {k!r}. Valid: {', '.join(_ALL_KINDS)}")

    seed = args.seed if args.seed is not None else random.randint(0, 2**31 - 1)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out) if args.out else Path(f"replays/watch_{ts}.mp4")

    from dotenv import load_dotenv
    load_dotenv()
    import os
    novice = args.novice or (os.getenv("TEAM_TRACK") == "novice")

    run_episode(
        agents=kinds,
        seed=seed,
        novice=novice,
        fps=args.fps,
        out_path=out_path,
        grid_size=args.grid,
        num_iters=args.iters,
    )


if __name__ == "__main__":
    main()
