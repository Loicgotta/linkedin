"""
Speech-to-Speech AI Agent
- Records audio from microphone
- Transcribes with OpenAI Whisper
- Processes with GPT-4o to understand intent and generate response
- If user asks to "publish" something, sends a POST to the configured webhook
- Converts response to speech with OpenAI TTS and plays it back
"""

import io
import json
import os
import struct
import tempfile
import wave

import requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
WEBHOOK_URL = os.getenv("WEBHOOK_URL")

SYSTEM_PROMPT = """Tu es un assistant vocal intelligent. Tu parles en français.

Quand l'utilisateur te demande de "publier", "poster", "partager" ou "envoyer" quelque chose
(par exemple sur LinkedIn, les réseaux sociaux, etc.), tu dois:
1. Extraire la description de ce qu'il veut publier
2. Répondre en confirmant que tu vas publier
3. Inclure dans ta réponse le marqueur spécial [PUBLISH: <description>] où <description> est
   un résumé clair de ce que l'utilisateur veut publier.

Si l'utilisateur ne demande pas de publier, réponds normalement sans le marqueur [PUBLISH:].
"""

# Audio recording settings
RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # 16-bit
CHUNK = 1024
SILENCE_THRESHOLD = 500
SILENCE_DURATION = 2.0  # seconds of silence to stop recording


def record_audio():
    """Record audio from microphone until silence is detected."""
    try:
        import pyaudio
    except ImportError:
        print("pyaudio non installé. Installation: pip install pyaudio")
        print("Sur Ubuntu/Debian: sudo apt-get install portaudio19-dev python3-pyaudio")
        raise

    p = pyaudio.PyAudio()
    stream = p.open(
        format=pyaudio.paInt16,
        channels=CHANNELS,
        rate=RATE,
        input=True,
        frames_per_buffer=CHUNK,
    )

    print("\n🎙️  Parlez maintenant... (silence pendant 2s pour arrêter)")
    frames = []
    silent_chunks = 0
    max_silent_chunks = int(SILENCE_DURATION * RATE / CHUNK)
    has_speech = False

    try:
        while True:
            data = stream.read(CHUNK, exception_on_overflow=False)
            frames.append(data)

            # Check volume level
            samples = struct.unpack(f"<{CHUNK}h", data)
            rms = (sum(s * s for s in samples) / CHUNK) ** 0.5

            if rms > SILENCE_THRESHOLD:
                silent_chunks = 0
                has_speech = True
            else:
                silent_chunks += 1

            if has_speech and silent_chunks >= max_silent_chunks:
                break
    except KeyboardInterrupt:
        pass

    stream.stop_stream()
    stream.close()
    p.terminate()

    if not has_speech:
        return None

    # Save to temporary WAV file
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    with wave.open(tmp.name, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(RATE)
        wf.writeframes(b"".join(frames))

    return tmp.name


def transcribe(audio_path):
    """Transcribe audio file using OpenAI Whisper."""
    with open(audio_path, "rb") as f:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            language="fr",
        )
    os.unlink(audio_path)
    return transcript.text


def chat(messages):
    """Send messages to GPT-4o and get a response."""
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
    )
    return response.choices[0].message.content


def speak(text):
    """Convert text to speech and play it."""
    response = client.audio.speech.create(
        model="tts-1",
        voice="nova",
        input=text,
        response_format="mp3",
    )

    tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
    tmp.write(response.content)
    tmp.close()

    # Try different playback methods
    import subprocess
    import shutil

    if shutil.which("mpv"):
        subprocess.run(["mpv", "--no-terminal", tmp.name], capture_output=True)
    elif shutil.which("ffplay"):
        subprocess.run(["ffplay", "-nodisp", "-autoexit", tmp.name], capture_output=True)
    elif shutil.which("aplay"):
        # Convert mp3 to wav first with ffmpeg if available
        if shutil.which("ffmpeg"):
            wav_tmp = tmp.name.replace(".mp3", ".wav")
            subprocess.run(["ffmpeg", "-y", "-i", tmp.name, wav_tmp], capture_output=True)
            subprocess.run(["aplay", wav_tmp], capture_output=True)
            os.unlink(wav_tmp)
        else:
            print("(Pas de lecteur audio trouvé. Installez mpv, ffplay ou ffmpeg+aplay)")
    else:
        print("(Pas de lecteur audio trouvé. Installez mpv ou ffmpeg)")

    os.unlink(tmp.name)


def send_to_webhook(description):
    """Send a publish request to the configured webhook."""
    payload = {
        "action": "publish",
        "description": description,
    }
    try:
        resp = requests.post(WEBHOOK_URL, json=payload, timeout=10)
        print(f"📤 Webhook envoyé (status {resp.status_code})")
        return resp.status_code == 200
    except requests.RequestException as e:
        print(f"❌ Erreur webhook: {e}")
        return False


def extract_publish_content(response_text):
    """Extract publish description from [PUBLISH: ...] marker if present."""
    import re
    match = re.search(r"\[PUBLISH:\s*(.+?)\]", response_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def clean_response(text):
    """Remove [PUBLISH: ...] marker from text for speech output."""
    import re
    return re.sub(r"\[PUBLISH:\s*.+?\]", "", text, flags=re.DOTALL).strip()


def main():
    print("=" * 50)
    print("🤖 Agent Vocal IA - Speech to Speech")
    print("=" * 50)
    print("Commandes: parlez pour interagir, Ctrl+C pour quitter")
    print("Dites 'publie', 'poste' ou 'partage' pour envoyer au webhook")
    print()

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    while True:
        try:
            audio_path = record_audio()
            if audio_path is None:
                print("(Pas de parole détectée, réessayez)")
                continue

            # Transcribe
            print("📝 Transcription en cours...")
            text = transcribe(audio_path)
            print(f"   Vous: {text}")

            if not text.strip():
                continue

            # Chat
            messages.append({"role": "user", "content": text})
            print("🤔 Réflexion...")
            response = chat(messages)
            messages.append({"role": "assistant", "content": response})

            # Check for publish intent
            publish_desc = extract_publish_content(response)
            if publish_desc:
                print(f"📋 Publication détectée: {publish_desc}")
                send_to_webhook(publish_desc)

            # Speak the cleaned response
            clean_text = clean_response(response)
            print(f"   Agent: {clean_text}")
            print("🔊 Lecture audio...")
            speak(clean_text)

        except KeyboardInterrupt:
            print("\n\n👋 Au revoir!")
            break


if __name__ == "__main__":
    main()
