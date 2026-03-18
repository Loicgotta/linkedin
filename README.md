# Agent Vocal IA - Speech to Speech

Agent conversationnel vocal utilisant l'**OpenAI Realtime API** (WebSocket) pour du speech-to-speech natif avec latence minimale.

Quand vous demandez de "publier" ou "poster" quelque chose, l'agent appelle automatiquement un outil qui envoie une requête POST au webhook n8n configuré.

## Architecture

```
Navigateur (micro) ←→ FastAPI WebSocket ←→ OpenAI Realtime API
                                ↓
                         Webhook n8n (POST)
```

- **Frontend** : capture micro + lecture audio PCM16 en temps réel
- **Backend** : proxy WebSocket entre le navigateur et OpenAI, gestion des function calls
- **OpenAI Realtime API** : speech-to-speech natif (pas de chaîne Whisper→GPT→TTS)

## Déploiement sur Render

1. Créez un nouveau **Web Service** sur Render
2. Connectez ce repo
3. Render détectera le `Dockerfile` automatiquement
4. Configurez les variables d'environnement :
   - `OPENAI_API_KEY` : votre clé API OpenAI
   - `WEBHOOK_URL` : URL du webhook n8n

## Développement local

```bash
pip install -r requirements.txt

# Configurez .env
echo "OPENAI_API_KEY=sk-..." > .env
echo "WEBHOOK_URL=https://..." >> .env

python server.py
```

Ouvrez http://localhost:8000 et cliquez sur le micro.
