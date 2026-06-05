"""Runs the ASR server."""

# Unless you want to do something special with the server, you shouldn't need
# to change anything in this file.


import base64

from asr_manager import ASRManager
from fastapi import FastAPI, Request

app = FastAPI()
manager = ASRManager()

@app.post("/asr")
async def asr(request: Request) -> dict[str, list[str]]:
    inputs_json = await request.json()
    audio_bytes_list = [
        base64.b64decode(instance["b64"])
        for instance in inputs_json["instances"]
    ]
    predictions = manager.batch_asr(audio_bytes_list)
    return {"predictions": predictions}

@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint for the server."""
    return {"message": "health ok"}
