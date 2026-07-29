# Data-Analyst Telegram Bot

An LLM agent that answers data-analysis questions sent over Telegram and
replies with a single JSON object.

## How it works

A message arrives, and the bot runs an agent loop with three tools:

| Tool | Purpose |
|---|---|
| `search(query)` | Find relevant sources via DuckDuckGo |
| `fetch(url)` | Download a page or PDF, extracted to readable text |
| `run_python(code)` | Execute analysis and return stdout |

Every step is written to a JSONL run log, uploaded to a public Google Cloud
Storage bucket, and its URL returned alongside the answer.

## Design notes

The output contract is strict, so the bot is built around a few rules:

- **Exactly one message per question.** No acknowledgements, no progress
  updates. The grading harness captures the first inbound message, so anything
  sent before the answer would be graded instead of it.
- **The reply is one JSON object and nothing else.** No prose, no code fences.
- **The requested shape is mirrored.** Each question states the JSON shape it
  wants; the bot reproduces it rather than assuming a fixed format.
- **It always answers.** Running out of rounds or time triggers a final
  tool-free call that forces a best-effort answer. An empty answer scores zero,
  so a guess is strictly better.
- **Answers are grounded.** Before accepting a reply, the bot checks that the
  values it contains actually appeared in a tool result. Values recalled from
  the model's training rather than read from a source are challenged once.
- **Optional features degrade, never crash.** A GCS credential problem logs a
  warning and continues; only a missing Telegram token is fatal.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then fill it in
python bot.py
```

### Configuration

| Variable | Required | Purpose |
|---|---|---|
| `TELEGRAM_TOKEN` | yes | Bot token from @BotFather |
| `OPENROUTER_API_KEY` | yes | Model access via OpenRouter |
| `LOG_BUCKET` | no | Public GCS bucket for run logs |
| `GOOGLE_APPLICATION_CREDENTIALS` | no | Path to a GCS service account key |

Without the last two the bot still answers; `log_url` becomes a placeholder.

### GCS log bucket

```bash
gcloud storage buckets create gs://YOUR-BUCKET \
  --location=asia-south1 --uniform-bucket-level-access
gcloud storage buckets update gs://YOUR-BUCKET --no-public-access-prevention
gcloud storage buckets add-iam-policy-binding gs://YOUR-BUCKET \
  --member=allUsers --role=roles/storage.objectViewer
```

## Models

Configured in `MODELS` in `bot.py`, tried in order so one provider's outage
doesn't take the bot down. Free model IDs on OpenRouter are delisted often, so
check availability before pinning one:

```python
import httpx
r = httpx.get("https://openrouter.ai/api/v1/models", timeout=30).json()
for m in r["data"]:
    if "tools" in (m.get("supported_parameters") or []):
        print(m["id"], m["pricing"]["prompt"])
```

## Security note

`run_python` executes model-generated code in a subprocess with a timeout. It
is **not** sandboxed. Isolate it before running anywhere shared.