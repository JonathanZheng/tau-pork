"""Shared bot name → AEManager constructor mapping.

Two bot generations are supported:
  V1  — the original named fork files (ae_manager*.py). Accessed via make_bot().
  V2  — the unified ae_manager_v2.AEManager parameterised by StrategyConfig.
        Accessed via make_bot_v2(). V2_BOT_KINDS lists all available configs.
"""

from ae_manager_new import AEManager as AEManagerNewer
from ae_manager_gemini import AEManager as AEManagerGemini
from ae_manager_fall import AEManager as AEManagerFAll
from ae_manager_f23 import AEManager as AEManagerF23
from ae_manager_best import AEManager as AEManagerBest
from ae_manager_bestv1 import AEManager as AEManagerBestV1
from ae_manager_bestv2 import AEManager as AEManagerBestV2
from ae_manager_bestv3 import AEManager as AEManagerBestV3
from ae_manager_defend import AEManager as AEManagerDefend
from ae_manager_claude import AEManager as AEManagerClaude
from ae_manager_claudev1 import AEManager as AEManagerClaudeV1
from ae_manager_claudev3 import AEManager as AEManagerClaudeV3
from ae_manager_claudev4 import AEManager as AEManagerClaudeV4
from ae_manager_opus import AEManager as AEManagerOpus
from ae_manager_gpt import AEManager as AEManagerGpt
from ae_manager_gptv1 import AEManager as AEManagerGptV1
from ae_manager_gptv2 import AEManager as AEManagerGptV2
from ae_manager_final import AEManager as AEManagerFinal


BOT_KINDS = [
    "claude", "claudev1", "claudev3", "claudev4", "newer", "gemini", "fall", "f23", "best", "bestv1", "bestv2", "bestv3", "defend" ,
    "opus", "gpt", "gptv1", "gptv2", "final"
]

# options: "newer", "fall", "f23"


def make_bot(kind: str, num_teams: int = 6):
    if kind == "newer":
        return AEManagerNewer(num_teams=num_teams)
    if kind == "gemini":
        return AEManagerGemini(num_teams=num_teams)
    if kind == "fall":
        return AEManagerFAll(num_teams=num_teams)
    if kind == "f23":
        return AEManagerF23(num_teams=num_teams)
    if kind == "best":
        return AEManagerBest(num_teams=num_teams)
    if kind == "bestv1":
        return AEManagerBestV1(num_teams=num_teams)
    if kind == "bestv2":
        return AEManagerBestV2(num_teams=num_teams)
    if kind == "bestv3":
        return AEManagerBestV3(num_teams=num_teams)
    if kind == "defend":
        return AEManagerDefend(num_teams=num_teams)
    if kind == "claude":
        return AEManagerClaude(num_teams=num_teams)
    if kind == "claudev1":
        return AEManagerClaudeV1(num_teams=num_teams)
    if kind == "claudev3":
        return AEManagerClaudeV3(num_teams=num_teams)
    if kind == "claudev4":
        return AEManagerClaudeV4(num_teams=num_teams)
    if kind == "gpt":
        return AEManagerGpt(num_teams=num_teams)
    if kind == "gptv1":
        return AEManagerGptV1(num_teams=num_teams)
    if kind == "gptv2":
        return AEManagerGptV2(num_teams=num_teams)
    if kind == "opus":
        return AEManagerOpus(num_teams=num_teams)
    if kind == "final":
        return AEManagerFinal(num_teams=num_teams)
    raise ValueError(f"unknown bot kind: {kind!r}")


# ── V2 registry ───────────────────────────────────────────────────────────────

from strategy_config import NAMED_CONFIGS, V2_BOT_KINDS  # noqa: E402


def make_bot_v2(config_name: str, num_teams: int = 6):
    """Instantiate the unified ae_manager_v2.AEManager with a named StrategyConfig."""
    from ae_manager_v2 import AEManager  # local import to keep V1 paths load-safe
    cfg = NAMED_CONFIGS.get(config_name)
    if cfg is None:
        raise ValueError(
            f"unknown v2 config: {config_name!r}. "
            f"Available: {list(NAMED_CONFIGS.keys())}"
        )
    return AEManager(cfg=cfg, num_teams=num_teams)

