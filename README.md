# Agent Vocal IA - Speech to Speech

Agent conversationnel vocal qui utilise OpenAI pour la reconnaissance vocale (Whisper), la génération de réponses (GPT-4o) et la synthèse vocale (TTS).

Quand vous demandez de "publier" ou "poster" quelque chose, l'agent envoie automatiquement une requête POST au webhook configuré avec la description du contenu à publier.

## Installation

```bash
# Installer les dépendances système (Ubuntu/Debian)
sudo apt-get install portaudio19-dev mpv

# Installer les dépendances Python
pip install -r requirements.txt
```

## Configuration

Créez un fichier `.env` à la racine :

```
OPENAI_API_KEY=votre-clé-openai
WEBHOOK_URL=https://votre-webhook-url
```

## Utilisation

```bash
python agent.py
```

- Parlez dans votre microphone pour interagir
- Dites "publie", "poste" ou "partage" suivi du contenu pour déclencher le webhook
- Ctrl+C pour quitter
