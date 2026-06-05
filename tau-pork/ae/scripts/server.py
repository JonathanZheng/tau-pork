"""
server.py — Flask inference server for the Bomberman agent (port 5005).

Implements the API expected by the TIL evaluation harness:

  POST /ae  (no body)           → reset belief state for a new episode
  POST /ae  (JSON body)         → return predicted action
  GET  /ae                      → health check

Request format
--------------
  {"instances": [{"observation": <obs_dict>}]}

Response format
---------------
  {"predictions": [{"action": <int 0-5>}]}

Pure-algorithmic: routes every observation through `AEManager.ae()`.
"""

from __future__ import annotations

import argparse
import json
import logging

from flask import Flask, Response, jsonify, request

from ae_manager import AEManager

log = logging.getLogger("bomberman_server")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

app = Flask(__name__)
_ae: AEManager | None = None


def _reset() -> None:
    global _ae
    _ae = AEManager()
    log.info("Belief state reset for new episode.")


@app.route("/ae", methods=["GET"])
def health_check() -> Response:
    return jsonify({"status": "ok"})


@app.route("/ae", methods=["POST"])
def predict() -> Response:
    raw_data = request.get_data()

    if not raw_data or raw_data.strip() in (b"", b"null", b"{}"):
        _reset()
        return jsonify({"status": "reset"})

    try:
        body = json.loads(raw_data)
        obs = body["instances"][0]["observation"]
    except (json.JSONDecodeError, KeyError, IndexError) as exc:
        log.error(f"Bad request: {exc}")
        return jsonify({"error": str(exc)}), 400

    if _ae is None:
        _reset()

    action = _ae.ae(obs)
    log.debug(
        f"step={obs.get('step', 0)} loc={obs.get('location')} "
        f"bombs={obs.get('team_bombs', 0)} → action={action}"
    )
    return jsonify({"predictions": [{"action": int(action)}]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bomberman inference server (algo-only)")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    if args.debug:
        log.setLevel(logging.DEBUG)

    _reset()
    log.info(f"Starting inference server on port {args.port} …")
    app.run(host="0.0.0.0", port=args.port, debug=False, threaded=False)
