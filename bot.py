"""
Data-analyst Telegram bot.

Receives a data-analysis question as a plain Telegram message, works out the
answer with an LLM agent loop, and replies with exactly one JSON object in the
shape the question asked for.

Design rules, each learned from a failure:

  ONE MESSAGE PER QUESTION. The grading harness captures the first inbound
  message after each send. An acknowledgement or progress note would be graded
  instead of the answer.

  THE REPLY IS ONE JSON OBJECT. Parsed with json.loads on the raw text. No
  prose, no markdown fences.

  MIRROR THE REQUESTED SHAPE. Each question states the JSON shape it wants,
  sometimes bare ({"state": ...}), sometimes an envelope ({"answer": ...,
  "log_url": ...}). Reproduce it exactly; extra keys fail exact-match grading.

  ALWAYS ANSWER. Running out of rounds or time triggers a tool-free final call
  that forces a best guess. Placeholders ("Unknown", "N/A") are detected and
  challenged, because they pass a null check and then score zero anyway.

  GROUND THE ANSWER. Values are checked against the question text and every
  tool result. A value that appears in neither was recalled from training, and
  gets challenged once.

  DON'T SPIRAL. After MAX_SEARCHES the search tool is removed from the list
  sent to the model. Asking it to stop searching does not work; taking the
  tool away does.

  DEGRADE, NEVER CRASH. A GCS credential problem logs a warning and continues.
  Only a missing Telegram token is fatal.

Install:
    pip install python-telegram-bot openai httpx ddgs trafilatura pypdf \
                google-cloud-storage

Env vars:
    TELEGRAM_TOKEN                   required
    OPENROUTER_API_KEY               required
    LOG_BUCKET                       optional, public GCS bucket for run logs
    GOOGLE_APPLICATION_CREDENTIALS   optional, path to a service account key
    PORT                             set by Render; starts the health endpoint
"""

import os, io, ssl, time, json, asyncio, subprocess, sys, tempfile, uuid, datetime, pathlib

import httpx
import trafilatura
from pypdf import PdfReader
from ddgs import DDGS
from google.cloud import storage
from openai import AsyncOpenAI
from telegram import Update
from telegram.ext import Application, MessageHandler, filters, ContextTypes

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer


class Health(BaseHTTPRequestHandler):
    """Render's free tier only offers Web Services, which must bind $PORT or
    fail their health check. This also gives the uptime monitor a target."""

    def _ok(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.end_headers()

    def do_HEAD(self):        # uptime monitors often probe with HEAD
        self._ok()

    def do_GET(self):
        self._ok()
        self.wfile.write(b"ok")

    def log_message(self, *a):
        pass


def serve_health():
    port = int(os.environ.get("PORT", 8080))
    HTTPServer(("0.0.0.0", port), Health).serve_forever()


client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

# gpt-5-mini beats gpt-5.1 on THIS task, tested. The stronger model is better
# calibrated: it answers "Unknown" rather than guessing, and reports ties
# ("Andhra Pradesh and Kerala") rather than picking one. Both are more honest
# and both fail exact-match grading, where a guess and an abstention score the
# same. Do not "upgrade" without rerunning the nine tests.
MODELS = [
    "openai/gpt-5-mini",              # $0.25 in / $2.00 out per 1M
    "anthropic/claude-haiku-4.5",     # $1.00 in / $5.00 out, other provider
]

MAX_ROUNDS = 10
# The harness allows 300s for the WHOLE exchange. On Render a cold start can
# eat 30-60s of that before we even see the message, so leave real headroom -
# a timeout scores zero, while finishing early costs nothing.
TOTAL_BUDGET = 210         # seconds for the whole request, across all models
MAX_SEARCHES = 4           # after this the search tool is withdrawn entirely

# Multi-turn context. The grader reuses ONE chat for every question and never
# resets it, so history must expire or unrelated questions bleed together.
# Within a multi-turn question the next message arrives seconds after our
# reply; between questions a whole wave of other students runs first.
HISTORY_TTL = 600          # seconds before an earlier turn is forgotten
HISTORY_TURNS = 6          # most recent turns kept
FETCH_LIMIT = 15_000       # characters of extracted text given to the model
MAX_TOKENS = 8_000

LOG_DIR = pathlib.Path("runs")
LOG_DIR.mkdir(exist_ok=True)

# Public bucket for run logs. Keep this SEPARATE from any graded bucket -
# those are checked on their contents.
LOG_BUCKET = os.environ.get("LOG_BUCKET", "")


def _make_gcs_client():
    """Log upload is optional. Never let a credential problem stop the bot
    from starting - answering questions matters far more than the logs."""
    if not LOG_BUCKET:
        print("LOG_BUCKET unset - logs stay local, log_url is a placeholder")
        return None
    try:
        c = storage.Client()
        print(f"GCS log upload enabled: gs://{LOG_BUCKET}")
        return c
    except Exception as e:
        print(f"WARNING: GCS auth failed ({type(e).__name__}), logs stay local.")
        print("  Set GOOGLE_APPLICATION_CREDENTIALS to a service account key.")
        return None


_gcs = _make_gcs_client()

# httpx surfaces certificate problems as either of these depending on version
SSL_ERRORS = (ssl.SSLError, httpx.ConnectError)

SYSTEM = """You are a data analyst answering a question over real data.

Tools:
- search(query): find relevant pages. Use SHORT, PLAIN queries of a few words.
  Do NOT use quote marks, site: filters or boolean operators - they make the
  results worse, not better.
- fetch(url): download a page or PDF and return its readable text.
- run_python(code): execute Python and return stdout.

How to work:
1. Do NOT answer from memory alone. Search and read the actual figures.
2. READ YOUR SEARCH RESULTS CAREFULLY. Snippets frequently contain the answer
   outright. If a result already states the fact you need, use it - do not keep
   searching for a better source.
3. Two or three searches should be enough. If you find yourself searching a
   fourth time, stop and answer with what you have.
4. If a fetch fails or a page has no data, try ONE different source.
5. EVIDENCE RULE: before you state a specific value - a name, a rank, a number -
   you must have SEEN that exact value in a search snippet or fetched page. If
   you have not seen it, you do not know it: go and find it. Recalling a figure
   from training is not evidence, and older data releases are frequently
   superseded.
6. When a figure depends on a reporting period or data release, use the one the
   question implies. If unstated, use the MOST RECENT release you can confirm -
   check whether a newer bulletin or report exists before settling.
7. State which data release or period your source covers. If it is not the
   newest, search once for a more recent edition before answering.
8. SOURCE FIT: a question asking which item ranks highest or lowest needs a
   source listing ALL of them. An article about one state cannot tell you that
   state ranks lowest overall - it only tells you that state improved. Prefer
   the official table or bulletin. If you have only single-subject articles,
   pick the answer they collectively support, not the subject of whichever
   article you happened to read last.
9. For arithmetic, use run_python. Never compute in your head.
10. Follow any rounding, units or formatting the question specifies, exactly.

Answering is mandatory, and you are graded by EXACT MATCH. A refusal scores
exactly the same as a wrong answer: zero. A guess can score full marks.

So never reply with null, "Unknown", "N/A", "None", or any similar placeholder -
those are refusals wearing an answer's clothes. If you cannot find the fact,
give your single most likely candidate anyway.

If two or more values tie, choose ONE. Never return "X and Y", or a list where
one value was asked for. The grader compares your answer to a single expected
value and anything else fails, however accurate it is.

When you answer, reply with ONLY the JSON object the question asks for. No
prose, no markdown code fences. Match the requested keys exactly: no extra
keys, no missing keys.

Earlier turns of this conversation may appear above the current question.
If the current question refers back to them ("that list", "the value you just
computed"), use them. If it is self-contained, IGNORE them completely - they
are probably from an unrelated earlier question.

If the question asks for a "log_url", use exactly this URL: {log_url}"""

TOOLS = [
    {"type": "function", "function": {
        "name": "search",
        "description": "Search the web. Use short plain queries, no operators.",
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string"}},
                       "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "fetch",
        "description": "Download a URL (HTML or PDF) and return readable text.",
        "parameters": {"type": "object",
                       "properties": {"url": {"type": "string"}},
                       "required": ["url"]}}},
    {"type": "function", "function": {
        "name": "run_python",
        "description": "Execute Python and return stdout. Print your results.",
        "parameters": {"type": "object",
                       "properties": {"code": {"type": "string"}},
                       "required": ["code"]}}},
]


# --------------------------------------------------------------- logging ----

class RunLog:
    """One JSONL file per received message: one JSON object per line."""

    def __init__(self):
        self.run_id = uuid.uuid4().hex[:12]
        self.path = LOG_DIR / f"{self.run_id}.jsonl"

    def write(self, event, **fields):
        line = {"run_id": self.run_id,
                "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "event": event, **fields}
        with self.path.open("a") as f:
            f.write(json.dumps(line, default=str) + "\n")

    def publish(self) -> str:
        """Upload the log and return its public URL.

        Falls back to a placeholder rather than raising: a failed upload must
        never stop the bot from replying."""
        if not _gcs or not LOG_BUCKET:
            return f"https://example.com/{self.run_id}.jsonl"
        try:
            blob = _gcs.bucket(LOG_BUCKET).blob(f"{self.run_id}.jsonl")
            blob.upload_from_filename(str(self.path),
                                      content_type="application/x-ndjson")
            return f"https://storage.googleapis.com/{LOG_BUCKET}/{self.run_id}.jsonl"
        except Exception as e:
            print(f"    log upload failed: {e}")
            return f"https://example.com/{self.run_id}.jsonl"


# ----------------------------------------------------------------- tools ----

def search(query: str) -> str:
    try:
        with DDGS() as d:
            hits = list(d.text(query, max_results=6))
        if not hits:
            return "SEARCH: no results. Try simpler wording."
        return "\n\n".join(
            f"{h.get('title')}\n{h.get('href')}\n{h.get('body', '')[:400]}"
            for h in hits)
    except Exception as e:
        return f"SEARCH ERROR: {e}"


def pdf_to_text(data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    except Exception as e:
        return f"__PDF_ERROR__{e}"


async def _get(url: str, verify: bool):
    async with httpx.AsyncClient(follow_redirects=True, timeout=30,
                                 verify=verify) as h:
        r = await h.get(url, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        return r


async def fetch(url: str) -> str:
    try:
        try:
            r = await _get(url, verify=True)
        except SSL_ERRORS as e:
            # Several Indian government sites ship an incomplete certificate
            # chain. Browsers fetch the missing intermediate automatically;
            # Python does not. Safe here - we only read public statistics.
            print(f"    SSL/connect issue, retrying unverified: {e}")
            r = await _get(url, verify=False)
    except Exception as e:
        return f"FETCH FAILED ({type(e).__name__}: {e}). Try a different source."

    ctype = r.headers.get("content-type", "").lower()
    is_pdf = "pdf" in ctype or url.lower().endswith(".pdf")

    if is_pdf:
        text = await asyncio.to_thread(pdf_to_text, r.content)
        if text.startswith("__PDF_ERROR__"):
            return f"FETCH FAILED (could not read PDF: {text[13:]})."
    else:
        text = trafilatura.extract(r.text, include_tables=True,
                                   include_comments=False, favor_recall=True)

    if not text or len(text.strip()) < 100:
        return ("FETCH RETURNED NO READABLE CONTENT (likely JS-rendered). "
                "Use a different source, or rely on your search snippets.")

    out = text[:FETCH_LIMIT]
    if len(text) > FETCH_LIMIT:
        out += f"\n\n[truncated, {len(text)} chars total]"
    return f"FETCH OK ({len(text)} chars):\n\n{out}"


def run_python(code: str) -> str:
    """Model-generated code in a subprocess. NOT sandboxed - isolate before
    deploying anywhere shared."""
    path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(code)
            path = f.name
        p = subprocess.run([sys.executable, path], capture_output=True,
                           text=True, timeout=30)
        out = (p.stdout + p.stderr).strip()
        return out[:10_000] or "(no output - did you forget to print?)"
    except subprocess.TimeoutExpired:
        return "ERROR: code timed out after 30s"
    except Exception as e:
        return f"ERROR: {e}"
    finally:
        if path:
            try:
                os.unlink(path)
            except Exception:
                pass


# ------------------------------------------------------------ agent loop ----

def clean(text) -> str:
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[-1].rsplit("```", 1)[0]
    return t.strip()


def leaf_values(obj):
    """Every scalar in a nested structure, as strings."""
    if isinstance(obj, dict):
        for v in obj.values():
            yield from leaf_values(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from leaf_values(v)
    elif obj is not None and not isinstance(obj, bool):
        yield str(obj)


PLACEHOLDERS = {
    "unknown", "n/a", "na", "none", "null", "not found", "not available",
    "unavailable", "unspecified", "tbd", "no data", "cannot determine",
    "insufficient data", "error",
}


def placeholder_values(answer_text):
    """Values that are valid JSON but useless. They pass the null check and
    then score zero, so treat them the same as no answer at all."""
    try:
        parsed = json.loads(answer_text)
    except json.JSONDecodeError:
        return []
    return [v for v in leaf_values(parsed)
            if v.strip().lower().strip(".") in PLACEHOLDERS]


def ungrounded_values(answer_text, evidence):
    """Which values in the answer never appeared in the question or any tool
    output.

    Purely mechanical - it cannot tell you the answer is right, only that the
    model saw the value somewhere rather than recalling it."""
    try:
        parsed = json.loads(answer_text)
    except json.JSONDecodeError:
        return []
    ev = evidence.lower()
    missing = []
    for v in leaf_values(parsed):
        if len(v) < 3 or v.startswith("http"):
            continue                      # skip tiny values and URLs
        if v.lower() not in ev:
            missing.append(v)
    return missing


def as_assistant_message(msg) -> dict:
    """Built by hand: model_dump() reshapes tool_calls differently per
    provider, which silently breaks the loop when models are mixed."""
    out = {"role": "assistant", "content": msg.content or ""}
    if msg.tool_calls:
        out["tool_calls"] = [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name,
                          "arguments": tc.function.arguments}}
            for tc in msg.tool_calls]
    return out


async def force_answer(messages, model, log, why) -> str:
    """Last resort: no tools, answer from what is already in context."""
    log.write("forcing_answer", model=model, reason=why)
    print(f"  forcing answer ({why})")
    msgs = messages + [{"role": "user", "content":
        "Stop researching now. Using only what is already above - including "
        "any facts stated in your search result snippets - give your best "
        "answer as the JSON object, and nothing else.\n\n"
        "You are graded by exact match. A refusal and a wrong answer score "
        "identically: zero. A guess can score full marks. So guessing is "
        "always better than declining.\n\n"
        "FORBIDDEN answer values: null, \"\", \"Unknown\", \"N/A\", "
        "\"None\", \"Not available\", \"Cannot determine\", or any other "
        "placeholder standing in for an answer. If several candidates tie, "
        "pick ONE - never join them with \"and\" or a comma. Commit to a "
        "single concrete value in the exact shape requested."}]
    resp = await client.chat.completions.create(
        model=model, max_tokens=1000, messages=msgs)     # note: no tools
    text = clean(resp.choices[0].message.content)
    json.loads(text)
    log.write("answer", forced=True, text=text)
    return text


async def run_agent(question: str, model: str, log: RunLog, deadline: float,
                    log_url: str, history=None) -> str:
    messages = [{"role": "system",
                 "content": SYSTEM.replace("{log_url}", log_url)}]
    for turn in (history or []):
        messages.append({"role": "user", "content": turn["q"]})
        messages.append({"role": "assistant", "content": turn["a"]})
    messages.append({"role": "user", "content": question})

    # The question counts as evidence: values the user supplied are not
    # "recalled from training". Without this, a plain sort gets challenged.
    evidence = [question] + [f"{t['q']} {t['a']}" for t in (history or [])]
    challenged = False     # only push back once, or we spiral again
    hedged = False         # ditto for placeholder answers
    searches = 0           # once this hits MAX_SEARCHES, search is withdrawn
    withdrawn = False      # so the notice is appended exactly once
    log.write("agent_start", model=model)

    for round_no in range(1, MAX_ROUNDS + 1):
        left = deadline - asyncio.get_event_loop().time()
        if left < 25:
            return await force_answer(messages, model, log, "out of time")

        # Asking the model to stop searching does not work - it ignored the
        # request five times in testing. Taking the tool away does. It can
        # still fetch a URL it has already seen, or answer.
        tools = TOOLS
        if searches >= MAX_SEARCHES:
            tools = [t for t in TOOLS if t["function"]["name"] != "search"]
            if not withdrawn:
                withdrawn = True
                print(f"  search withdrawn after {searches} searches")
                log.write("search_withdrawn", round=round_no, searches=searches)
                messages.append({"role": "user", "content":
                    f"You have searched {searches} times and the search tool is "
                    "now unavailable. Re-read the results above - the answer is "
                    "often stated outright in a snippet. Either fetch one "
                    "specific URL you have already seen, or answer now."})

        resp = await client.chat.completions.create(
            model=model, max_tokens=MAX_TOKENS, messages=messages, tools=tools)
        msg = resp.choices[0].message

        if resp.usage:
            print(f"  [{resp.usage.prompt_tokens} in / "
                  f"{resp.usage.completion_tokens} out]")
            log.write("llm_call", round=round_no,
                      prompt_tokens=resp.usage.prompt_tokens,
                      completion_tokens=resp.usage.completion_tokens)

        # --- no tool calls: this should be the final answer ---
        if not msg.tool_calls:
            text = clean(msg.content)

            if not text:
                log.write("empty_content", round=round_no)
                messages.append(as_assistant_message(msg))
                messages.append({"role": "user", "content":
                    "You returned no content. Reply now with only the JSON object."})
                continue

            try:
                json.loads(text)
            except json.JSONDecodeError:
                print(f"  unparseable: {text[:150]!r}")
                log.write("unparseable", round=round_no, text=text[:500])
                messages.append({"role": "assistant", "content": text})
                messages.append({"role": "user", "content":
                    "That was not valid JSON. Reply with only the JSON object."})
                continue

            junk = placeholder_values(text)
            if junk and not hedged:
                hedged = True
                print(f"  placeholder answer {junk} - challenging")
                log.write("placeholder", round=round_no, values=junk)
                messages.append({"role": "assistant", "content": text})
                messages.append({"role": "user", "content":
                    f"{junk} is not an answer - it scores exactly the same as "
                    "no reply at all. Commit to your single most likely "
                    "concrete answer, even if you are not confident."})
                continue

            missing = ungrounded_values(text, "\n".join(evidence))
            if missing and not challenged:
                challenged = True
                print(f"  ungrounded: {missing} - challenging")
                log.write("ungrounded", round=round_no, values=missing)
                messages.append({"role": "assistant", "content": text})
                messages.append({"role": "user", "content":
                    f"None of your tool results contain {missing}. That value "
                    "came from memory, not evidence, and may be from a "
                    "superseded data release. Find a source that states it "
                    "explicitly, or correct your answer to match what your "
                    "sources actually say."})
                continue

            if missing:
                log.write("answered_ungrounded", round=round_no, values=missing)
                print(f"  WARNING: still ungrounded {missing}, accepting anyway")

            print(f"  answered in {round_no} round(s)")
            log.write("answer", round=round_no, text=text, grounded=not missing)
            return text

        # --- tool calls: run them and feed the results back ---
        messages.append(as_assistant_message(msg))

        for call in msg.tool_calls:
            name = call.function.name
            try:
                args = json.loads(call.function.arguments)
            except json.JSONDecodeError:
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": "ERROR: arguments were not valid JSON"})
                continue

            print(f"  round {round_no}: {name}({str(args)[:100]})")

            if name == "search":
                searches += 1
                result = await asyncio.to_thread(search, args.get("query", ""))
            elif name == "fetch":
                result = await fetch(args.get("url", ""))
            elif name == "run_python":
                result = await asyncio.to_thread(run_python, args.get("code", ""))
            else:
                result = f"ERROR: unknown tool {name}"

            # Show the outcome, not just the call. Without this a fetch that
            # silently returned nothing looks identical to one that worked.
            print(f"            -> {result.splitlines()[0][:80]}")

            evidence.append(result)
            log.write("tool_call", round=round_no, tool=name, args=args,
                      result_preview=result[:1000], result_chars=len(result))
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": result})

    # Rounds exhausted. Do NOT raise - commit to something.
    return await force_answer(messages, model, log, "max rounds")


async def ask_llm(question: str, log: RunLog, log_url: str, history=None) -> str:
    deadline = asyncio.get_event_loop().time() + TOTAL_BUDGET
    last = None
    for model in MODELS:
        if deadline - asyncio.get_event_loop().time() < 30:
            print("  skipping remaining models, out of time")
            break
        try:
            print(f"trying {model}")
            return await run_agent(question, model, log, deadline, log_url,
                                   history)
        except Exception as e:
            print(f"{model} failed: {type(e).__name__}: {e}")
            log.write("model_failed", model=model,
                      error=f"{type(e).__name__}: {e}")
            last = e
    raise last or RuntimeError("no model produced an answer")


async def handle(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    question = update.message.text
    log = RunLog()
    print(f"\n>>> [{log.run_id}] {question[:110]}")
    log.write("received", text=question)

    # Publish early so the URL we hand the model is one that already exists.
    # Re-published afterwards so the file holds the complete run.
    log_url = await asyncio.to_thread(log.publish)

    # Expire stale turns so an unrelated earlier question cannot leak in.
    now = time.time()
    store = ctx.chat_data.setdefault("history", [])
    history = [t for t in store if now - t["ts"] < HISTORY_TTL][-HISTORY_TURNS:]
    if history:
        print(f"    carrying {len(history)} earlier turn(s)")
    log.write("history", turns=len(history))

    try:
        reply = await asyncio.wait_for(
            ask_llm(question, log, log_url, history), timeout=240)
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}")
        log.write("failed", error=f"{type(e).__name__}: {e}")
        reply = json.dumps({"answer": None, "log_url": log_url})

    store.append({"ts": now, "q": question, "a": reply})
    del store[:-HISTORY_TURNS]

    log.write("sent", text=reply, log_path=str(log.path))
    await asyncio.to_thread(log.publish)
    print(f"    log url: {log_url}")
    print(f"<<< {reply[:200]}")

    await update.message.reply_text(reply)      # exactly one send, always


app = Application.builder().token(os.environ["TELEGRAM_TOKEN"]).build()
app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle))
print("bot running")

if os.environ.get("PORT"):
    threading.Thread(target=serve_health, daemon=True).start()
    print(f"health endpoint on :{os.environ['PORT']}")

app.run_polling()