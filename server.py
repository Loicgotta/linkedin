"""
Speech-to-Speech AI Agent - Server
Uses OpenAI Realtime API (WebSocket) for native speech-to-speech.
Proxies audio between the browser and OpenAI, handles function calls (publish).
Deployable on Render.
"""

import asyncio
import base64
import json
import logging
import os

import httpx
import websockets
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
WEBHOOK_URL = os.getenv(
    "WEBHOOK_URL",
    "https://n8n.srv793731.hstgr.cloud/webhook-test/19e5eb4c-a4ec-4069-9737-75aabc31a63e",
)
OPENAI_REALTIME_URL = "wss://api.openai.com/v1/realtime?model=gpt-4o-mini-realtime-preview"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("agent")

app = FastAPI(title="Speech-to-Speech Agent")

SYSTEM_INSTRUCTIONS = """Tu es un assistant vocal intelligent. Tu parles en français.

Tu as accès à un outil appelé "publish" que tu dois utiliser quand l'utilisateur
te demande de publier, poster, partager ou envoyer quelque chose sur LinkedIn
ou les réseaux sociaux.

Quand tu utilises l'outil publish, fournis une description claire et détaillée
de ce que l'utilisateur veut publier.

Si l'utilisateur ne demande pas de publier, réponds normalement en étant
concis et utile."""

SESSION_CONFIG = {
    "type": "session.update",
    "session": {
        "modalities": ["audio", "text"],
        "instructions": SYSTEM_INSTRUCTIONS,
        "voice": "coral",
        "input_audio_format": "pcm16",
        "output_audio_format": "pcm16",
        "input_audio_transcription": {"model": "whisper-1"},
        "turn_detection": {
            "type": "server_vad",
            "threshold": 0.5,
            "prefix_padding_ms": 300,
            "silence_duration_ms": 1000,
        },
        "tools": [
            {
                "type": "function",
                "name": "publish",
                "description": "Publie du contenu sur LinkedIn ou les réseaux sociaux. Utilise cet outil quand l'utilisateur demande de publier, poster, partager ou envoyer du contenu.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "description": {
                            "type": "string",
                            "description": "Description détaillée du contenu à publier",
                        }
                    },
                    "required": ["description"],
                },
            }
        ],
    },
}


async def send_to_webhook(description: str) -> bool:
    """Send a publish request to the configured webhook."""
    payload = {"action": "publish", "description": description}
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(WEBHOOK_URL, json=payload, timeout=10)
            logger.info(f"Webhook sent (status {resp.status_code}): {description[:80]}")
            return resp.status_code < 400
    except httpx.HTTPError as e:
        logger.error(f"Webhook error: {e}")
        return False


async def handle_openai_message(data: dict, openai_ws, client_ws: WebSocket):
    """Process a message from OpenAI Realtime API."""
    event_type = data.get("type", "")

    # Forward audio deltas to the browser
    if event_type == "response.audio.delta":
        audio_b64 = data.get("delta", "")
        if audio_b64:
            await client_ws.send_json({"type": "audio", "data": audio_b64})

    # Forward transcription of user input
    elif event_type == "conversation.item.input_audio_transcription.completed":
        transcript = data.get("transcript", "")
        if transcript:
            logger.info(f"User said: {transcript}")
            await client_ws.send_json({"type": "transcript_user", "text": transcript})

    # Forward assistant text
    elif event_type == "response.audio_transcript.delta":
        text = data.get("delta", "")
        if text:
            await client_ws.send_json({"type": "transcript_agent", "text": text})

    # Handle function calls
    elif event_type == "response.function_call_arguments.done":
        call_id = data.get("call_id", "")
        name = data.get("name", "")
        arguments = data.get("arguments", "{}")

        if name == "publish":
            try:
                args = json.loads(arguments)
                description = args.get("description", "")
                success = await send_to_webhook(description)
                result = (
                    "Publication envoyée avec succès!"
                    if success
                    else "Erreur lors de l'envoi de la publication."
                )
            except json.JSONDecodeError:
                result = "Erreur: arguments invalides."

            await client_ws.send_json(
                {"type": "function_call", "name": name, "result": result}
            )

            # Send function call result back to OpenAI
            await openai_ws.send(
                json.dumps(
                    {
                        "type": "conversation.item.create",
                        "item": {
                            "type": "function_call_output",
                            "call_id": call_id,
                            "output": result,
                        },
                    }
                )
            )
            # Request a new response after function call
            await openai_ws.send(json.dumps({"type": "response.create"}))

    elif event_type == "response.done":
        await client_ws.send_json({"type": "response_done"})

    elif event_type == "error":
        error = data.get("error", {})
        logger.error(f"OpenAI error: {error}")
        await client_ws.send_json({"type": "error", "message": str(error)})


@app.websocket("/ws")
async def websocket_endpoint(client_ws: WebSocket):
    """WebSocket endpoint that proxies between browser and OpenAI Realtime API."""
    await client_ws.accept()
    logger.info("Client connected")

    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "OpenAI-Beta": "realtime=v1",
    }

    try:
        async with websockets.connect(
            OPENAI_REALTIME_URL, additional_headers=headers
        ) as openai_ws:
            logger.info("Connected to OpenAI Realtime API")

            # Send session configuration
            await openai_ws.send(json.dumps(SESSION_CONFIG))
            logger.info("Session configured")

            async def forward_client_to_openai():
                """Forward audio from browser to OpenAI."""
                try:
                    while True:
                        msg = await client_ws.receive_json()
                        if msg.get("type") == "audio":
                            await openai_ws.send(
                                json.dumps(
                                    {
                                        "type": "input_audio_buffer.append",
                                        "audio": msg["data"],
                                    }
                                )
                            )
                except WebSocketDisconnect:
                    logger.info("Client disconnected")

            async def forward_openai_to_client():
                """Forward responses from OpenAI to browser."""
                try:
                    async for message in openai_ws:
                        data = json.loads(message)
                        await handle_openai_message(data, openai_ws, client_ws)
                except websockets.exceptions.ConnectionClosed:
                    logger.info("OpenAI connection closed")

            # Run both directions concurrently
            await asyncio.gather(
                forward_client_to_openai(),
                forward_openai_to_client(),
            )

    except Exception as e:
        logger.error(f"Connection error: {e}")
        try:
            await client_ws.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass


@app.get("/")
async def index():
    """Serve the frontend."""
    with open("static/index.html", "r") as f:
        return HTMLResponse(content=f.read())


@app.get("/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
