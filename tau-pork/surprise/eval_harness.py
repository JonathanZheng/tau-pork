"""Local eval harness — mirrors how the real competition scores you.

This is the participant-facing twin of the official SURPRISE eval job. ONE
process runs the whole thing: the real competition turn loop
(`game_runner.GameRunner`) plus either **19 in-process opponents** (default) or
**19 HTTP algo containers** (arena mode). The ONLY network call each turn in
default mode is to YOUR agent — over real HTTP `POST /observe`, exactly like
the live event.

Default (random opponents):
    you (player-0)  ◀──HTTP──  harness {engine + player-1..19 in-process RandomAgent}

Arena mode (set OPPONENT_URLS):
    you (player-0)  ◀──HTTP──  harness {engine}  ──HTTP──▶  algo-01..algo-19

Run with docker compose:
    # default:  docker compose up --build
    # arena:    docker compose -f docker-compose.yml -f docker-compose.arena.yml up --build

The scenario is FIXED so local runs are reproducible. MAX_TURNS, map size, and
the 19-opponent format match the real competition — but the map SEED here is a
local STAND-IN (67), NOT the competition seed. The real competition runs on a
predetermined map that is NOT disclosed, so a local PASS shows your agent runs
and survives on a representative map; it is not the exact competition map. Build
an agent that generalises — do not overfit to seed 67.
    GAME_SEED = 67 (stand-in)   MAX_TURNS = 300   map = 35 x 30
Knobs:
    PARTICIPANT_URL   where your server is          (default http://localhost:6700)
    OPPONENT_URLS     comma-separated list of 19    (omit → in-process RandomAgent)
                      HTTP opponent URLs for arena mode
"""

from __future__ import annotations

import asyncio
import os

import httpx

from engine.actions import ActionPayload, payload_from_dict
from game_runner import GameConfig, GameRunner, PlayerRegistration
from schemas.observation import build_observation

PARTICIPANT_ID = "player-0"
NUM_OPPONENTS = 19

# ── Fixed local scenario. MAX_TURNS / map / opponent count match the real eval;
#    the seed is a STAND-IN (the real competition map is predetermined & undisclosed).
GAME_SEED = 67  # local stand-in only — NOT the competition seed
MAX_TURNS = 300
MAP_WIDTH, MAP_HEIGHT = 35, 30
RESPONSE_TIMEOUT = 10.0  # per-turn budget for your server, same as the live event


def _make_opponent(pid: str):
    from baseline_random import RandomAgent

    return RandomAgent()


class HttpActor:
    """Drives one player slot via HTTP.  Uses a single persistent AsyncClient so
    connections are kept alive across turns — avoids a TCP handshake per call.
    Falls back to a fresh connection automatically on any transport error."""

    def __init__(self, url: str, timeout: float) -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.calls = 0
        self.errors = 0
        # created lazily on first decide() call (must be inside an async context)
        self._client: httpx.AsyncClient | None = None

    def _client_or_new(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client

    async def decide(self, observation: dict) -> ActionPayload | None:
        self.calls += 1
        try:
            r = await self._client_or_new().post(
                f"{self.url}/observe", json=observation
            )
            r.raise_for_status()
            return payload_from_dict(r.json())
        except Exception as exc:  # noqa: BLE001
            self.errors += 1
            # drop the client so the next call gets a fresh connection
            if self._client is not None:
                await self._client.aclose()
                self._client = None
            print(f"endpoint {self.url} error (call {self.calls}): {exc}")
            return None

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


class HarnessRunner(GameRunner):
    """Reuses the entire engine; overrides only the action-collection seam:
    player-0 → HTTP to the participant, players 1..19 → in-process opponents."""

    def __init__(self, registrations, config, actors: dict) -> None:
        super().__init__(registrations, config)
        self.actors = actors

    async def _collect_actions(self, player_urls):  # type: ignore[override]
        state = self.state
        alive = [pid for pid in player_urls if state.players[pid].alive]

        async def one(pid: str):
            obs = build_observation(
                state, pid, self.diplomacy, self.chat_log, self.config.max_turns
            )
            payload = await self.actors[pid].decide(obs)
            if payload is None:
                payload = ActionPayload(
                    player_id=pid, turn_number=state.turn_number, actions=[]
                )
            return pid, payload

        return dict(await asyncio.gather(*[one(pid) for pid in alive]))


async def _wait_healthy(url: str, timeout: float = 120.0) -> None:
    import time

    url = url.rstrip("/")
    deadline = time.monotonic() + timeout
    async with httpx.AsyncClient() as client:
        while time.monotonic() < deadline:
            try:
                if (await client.get(f"{url}/health", timeout=3.0)).status_code == 200:
                    print(f"  healthy: {url}")
                    return
            except Exception:
                pass
            await asyncio.sleep(2.0)
    raise SystemExit(
        f"server at {url} never became healthy within {timeout:.0f}s\n"
        "Make sure all containers started:  docker compose … up --build"
    )


def main() -> None:
    url = os.environ.get("PARTICIPANT_URL", "http://localhost:6700")
    opponent_urls_raw = os.environ.get("OPPONENT_URLS", "")
    # ARENA_MAX_TURNS lets you run short games for quick testing (e.g. 100).
    # Defaults to MAX_TURNS (300) so the official eval is never affected.
    _raw_turns = os.environ.get("ARENA_MAX_TURNS", "").strip()
    game_max_turns = int(_raw_turns) if _raw_turns.isdigit() else MAX_TURNS

    opp_ids = [f"player-{i}" for i in range(1, NUM_OPPONENTS + 1)]
    regs = [PlayerRegistration(PARTICIPANT_ID, PARTICIPANT_ID, "http://participant")]
    regs += [PlayerRegistration(pid, pid, "local://opponent") for pid in opp_ids]

    actor = HttpActor(url, RESPONSE_TIMEOUT)
    actors: dict = {PARTICIPANT_ID: actor}

    # ── Arena mode: OPPONENT_URLS set → HTTP calls to 19 algo containers ──────
    opp_urls: list[str] = []
    if opponent_urls_raw:
        opp_urls = [u.strip() for u in opponent_urls_raw.split(",") if u.strip()]
        if len(opp_urls) != NUM_OPPONENTS:
            print(
                f"WARNING: OPPONENT_URLS has {len(opp_urls)} entries "
                f"(expected {NUM_OPPONENTS}) — filling remaining with RandomAgent"
            )
        for pid, opp_url in zip(opp_ids, opp_urls):
            actors[pid] = HttpActor(opp_url, RESPONSE_TIMEOUT)
        # any remaining slots (should not happen) fall back to random
        for pid in opp_ids[len(opp_urls):]:
            actors[pid] = _make_opponent(pid)
        arena_mode = True
    else:
        # ── Default mode: 19 in-process random opponents ──────────────────────
        actors.update({pid: _make_opponent(pid) for pid in opp_ids})
        arena_mode = False

    config = GameConfig(
        seed=GAME_SEED,
        map_width=MAP_WIDTH,
        map_height=MAP_HEIGHT,
        max_turns=game_max_turns,
        response_timeout=RESPONSE_TIMEOUT,
    )

    mode_label = (
        f"arena — HTTP opponents ({len(opp_urls)} servers)"
        if arena_mode
        else "in-process RandomAgent × 19"
    )
    turns_label = (
        f"{game_max_turns} (ARENA_MAX_TURNS override)" if game_max_turns != MAX_TURNS
        else str(game_max_turns)
    )
    print(
        f"harness: player-0 ({url}) vs {NUM_OPPONENTS} opponents [{mode_label}] | "
        f"seed={GAME_SEED} {MAP_WIDTH}×{MAP_HEIGHT} turns={turns_label}"
    )

    # ── Wait for all HTTP endpoints in parallel ────────────────────────────────
    async def _wait_all() -> None:
        targets = [url] + opp_urls  # participant + any HTTP opponents
        if len(targets) > 1:
            print(f"waiting for {len(targets)} HTTP servers to become healthy …")
        await asyncio.gather(*[_wait_healthy(t) for t in targets])

    asyncio.run(_wait_all())

    runner = HarnessRunner(regs, config, actors)
    runner.initialise()
    asyncio.run(runner.run())

    alive = bool(runner.state.players[PARTICIPANT_ID].alive)
    turns = runner.state.turn_number

    # ── find overall winner ────────────────────────────────────────────────────
    all_ids = [PARTICIPANT_ID] + opp_ids
    survivors = [pid for pid in all_ids if runner.state.players[pid].alive]

    print("\n" + "=" * 60)
    if len(survivors) == 1:
        winner = survivors[0]
        label = "🏆  LAST ONE STANDING"
        tag   = "  ← YOU!" if winner == PARTICIPANT_ID else ""
        print(f"  {label}: {winner}{tag}")
    elif len(survivors) == 0:
        print("  💀  ALL ELIMINATED — mutual destruction at turn", turns)
    else:
        # turn limit: multiple survivors
        flag  = "🏆" if PARTICIPANT_ID in survivors else "💀"
        names = ", ".join(survivors)
        print(f"  {flag}  TURN LIMIT — survivors: {names}")
    print(f"  ended at turn {turns}/{config.max_turns}")
    print()

    if arena_mode:
        print(f"  {'ID':<12} {'status':<8} {'errors/calls':>12}")
        print(f"  {'-'*12} {'-'*8} {'-'*12}")
        # participant row first
        p0_status = "ALIVE 🏆" if alive else "dead"
        print(f"  {PARTICIPANT_ID:<12} {p0_status:<8} {actor.errors}/{actor.calls}")
        for pid, opp_url in zip(opp_ids, opp_urls):
            a = actors[pid]
            p_alive = runner.state.players[pid].alive
            status = "ALIVE" if p_alive else "dead"
            errs   = f"{a.errors}/{a.calls}" if isinstance(a, HttpActor) else "in-proc"
            print(f"  {pid:<12} {status:<8} {errs:>12}")
    else:
        p0_status = "PASS — SURVIVED" if alive else "FAIL — eliminated"
        print(f"  player-0: {p0_status}")
        print(f"  endpoint: {actor.calls} calls, {actor.errors} errors/timeouts")

    print("=" * 60)

    # close persistent HTTP connections
    async def _close_all() -> None:
        for a in actors.values():
            if isinstance(a, HttpActor):
                await a.aclose()
    asyncio.run(_close_all())

    # exit 0 only if player-0 is the sole survivor; non-zero otherwise
    # (useful for scripting: `docker compose … ; echo "exit $?"`)
    raise SystemExit(0 if (len(survivors) == 1 and survivors[0] == PARTICIPANT_ID) else 1)


if __name__ == "__main__":
    main()
