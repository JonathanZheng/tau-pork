To add new bot: assuming the belief state is the same 

<new bot>: Your new bot name (e.g. best) 

Name it ae_manager_<new bot>

Add it in bot_registry.py 

    from ae_manager_<new bot> import AEManager as AEManager<new bot>

    BOT_KINDS = [
        "newer", "gemini", "fall", "f23", "best", "<new bot>"]

    def make_bot():
        if kind == "<new bot>":
            return AEManager<new bot>(num_teams=num_teams)