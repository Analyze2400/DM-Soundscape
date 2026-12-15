import asyncio
import json
import logging
import math
import os
import random
import re
import shutil
import time
from contextlib import asynccontextmanager

import litellm
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv()

logger = logging.getLogger("dm_soundscape")

async def warm_up() -> None:
    # Warms the connection and prompt cache so the first real cue is fast.
    try:
        await call_llm("The party enters a quiet room.")
    except Exception as e:
        logger.warning("LLM warm-up failed: %s", e)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Every launch starts with an empty failure log.
    with open(FAILURES_PATH, "w", encoding="utf-8"):
        pass
    with open(TRANSACTION_PATH, "w", encoding="utf-8"):  # TEMPORARY debug log
        pass
    warm = asyncio.create_task(warm_up())
    yield
    warm.cancel()


app = FastAPI(title="DM Soundscape", lifespan=lifespan)

BASE_DIR = os.path.dirname(__file__)
STATIC_DIR = os.path.join(BASE_DIR, "static")
AUDIO_DIR = os.path.join(BASE_DIR, "audio")
CUES_PATH = os.path.join(BASE_DIR, "cues.jsonl")
CAMPAIGN_PATH = os.path.join(BASE_DIR, "campaign.md")  # built-in "default" campaign
CAMPAIGNS_DIR = os.path.join(BASE_DIR, "campaigns")
SELECTED_PATH = os.path.join(CAMPAIGNS_DIR, ".selected")
DEFAULT_CAMPAIGN = "default"
MAX_CAMPAIGN_CHARS = int(os.getenv("MAX_CAMPAIGN_CHARS", "4000"))
MAX_CAMPAIGN_NAME_LEN = 40
FAILURES_PATH = os.path.join(BASE_DIR, "failures.log")
TRANSACTION_PATH = os.path.join(BASE_DIR, "transaction.log")  # TEMPORARY debug log

BUILTIN_MOODS = ["calm", "tense", "combat", "mystery", "tavern", "horror", "triumph"]
MOOD_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]*(?: [a-z0-9_-]+)*$")
MAX_MOOD_NAME_LEN = 32
AUDIO_EXTS = (".mp3", ".ogg", ".wav", ".m4a", ".flac", ".opus")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "200")) * 1024 * 1024
UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9 ._()'&-]+")

MODEL = os.getenv("MODEL", "")
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "20"))
DEFAULT_MOOD = "calm"
INVALID_SFX = re.compile(r"[^a-z0-9 _-]+")
# USD per 1M tokens; env overrides take precedence: COST_IN_PER_MTOK / COST_OUT_PER_MTOK.
DEFAULT_COST_PER_MTOK = (0.15, 0.60)  # e.g. gpt-4o-mini-class pricing
try:
    COST_IN_PER_MTOK = float(os.getenv("COST_IN_PER_MTOK") or DEFAULT_COST_PER_MTOK[0])
    COST_OUT_PER_MTOK = float(os.getenv("COST_OUT_PER_MTOK") or DEFAULT_COST_PER_MTOK[1])
except ValueError:
    COST_IN_PER_MTOK, COST_OUT_PER_MTOK = DEFAULT_COST_PER_MTOK


class CueRequest(BaseModel):
    window_text: str
    window_seconds: float = 12.0


class CueLog(BaseModel):
    window_text: str = ""
    mood: str = ""
    sfx: list[str] = []
    mood_changed: bool = False
    decision_latency_ms: int = 0
    audio_latency_ms: int | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    model: str = ""


last_mood = {"mood": DEFAULT_MOOD}
last_window = {"text": ""}  # most recent narration buffer, reused when a keyword track ends
KEYWORD_LLM_TIMEOUT_S = 8


def normalize_mood(name: str) -> str:
    return " ".join(str(name).strip().lower().split())


def is_valid_mood_name(name: str) -> bool:
    return len(name) <= MAX_MOOD_NAME_LEN and bool(MOOD_NAME.match(name))


def list_moods() -> list[str]:
    """Built-in moods first, then any other valid folder under audio/."""
    custom = []
    if os.path.isdir(AUDIO_DIR):
        for entry in os.scandir(AUDIO_DIR):
            name = entry.name
            if entry.is_dir() and name not in BUILTIN_MOODS and is_valid_mood_name(name):
                custom.append(name)
    return BUILTIN_MOODS + sorted(custom)


def playable_moods() -> list[str]:
    """Moods with at least one track; the only ones worth offering to the LLM."""
    return [m for m in list_moods() if track_count(m)]


_prompt_cache: dict = {"key": None, "text": ""}


def campaign_path(name: str) -> str:
    if name == DEFAULT_CAMPAIGN:
        return CAMPAIGN_PATH
    return os.path.join(CAMPAIGNS_DIR, f"{name}.md")


def is_valid_campaign_name(name: str) -> bool:
    return len(name) <= MAX_CAMPAIGN_NAME_LEN and bool(MOOD_NAME.match(name))


def list_campaigns() -> list[str]:
    names = [DEFAULT_CAMPAIGN] if os.path.isfile(CAMPAIGN_PATH) else []
    if os.path.isdir(CAMPAIGNS_DIR):
        custom = [f[:-3] for f in os.listdir(CAMPAIGNS_DIR)
                  if f.endswith(".md") and f[:-3] != DEFAULT_CAMPAIGN and is_valid_campaign_name(f[:-3])]
        names += sorted(custom)
    return names


def selected_campaign() -> str:
    try:
        with open(SELECTED_PATH, encoding="utf-8") as f:
            name = f.read().strip()
    except OSError:
        name = DEFAULT_CAMPAIGN
    return name if name in list_campaigns() else DEFAULT_CAMPAIGN


def reset_llm_cache() -> None:
    """Drop the cached prompt so only the newly selected campaign is ever sent."""
    _prompt_cache.update(key=None, text="")


def system_prompt() -> str:
    """Built once per campaign/mood set and reused (byte-identical, so provider prompt caching hits)."""
    offered = playable_moods() or list_moods()
    name = selected_campaign()
    try:
        mtime = os.path.getmtime(campaign_path(name))
    except OSError:
        mtime = None
    key = (name, mtime, tuple(offered))
    if _prompt_cache["key"] == key:
        return _prompt_cache["text"]
    try:
        with open(campaign_path(name), encoding="utf-8") as f:
            campaign = re.sub(r"\n{3,}", "\n\n", f.read().strip())
    except OSError:
        campaign = "(none provided)"
    text = (
        "You are the score-keeper for a tabletop RPG. You pick background music mood from the "
        "Dungeon Master's narration.\n\n"
        "Respond with ONLY compact JSON, no markdown, no commentary, no explanation: "
        "{\"mood\": <one of " + ", ".join(offered) + ">, "
        '"sfx": [<up to 3 short sound effect names>]}. '
        'Example: {"mood": "tense", "sfx": ["door creak"]}\n\n'
        "Never reveal DM-only secrets and never invent player decisions.\n\n"
        "Campaign context:\n" + campaign
    )
    _prompt_cache.update(key=key, text=text)
    return text


def parse_cue_json(content: str) -> dict:
    text = (content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in response")
    data = json.loads(text[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("response is not a JSON object")
    mood = data.get("mood")
    if not isinstance(mood, str) or normalize_mood(mood) not in list_moods():
        raise ValueError(f"invalid mood: {mood!r}")
    sfx = data.get("sfx")
    return {
        "mood": normalize_mood(mood),
        "sfx": clean_sfx(sfx),
    }


def clean_sfx(sfx) -> list[str]:
    if not isinstance(sfx, list):
        return []
    out = []
    for name in sfx:
        if isinstance(name, str) and (clean := INVALID_SFX.sub("", name.strip().lower()).strip()):
            out.append(clean[:40])
    return out[:8]


def log_failure(stage: str, error: Exception | str, window_text: str = "") -> None:
    message = " ".join(str(error).split())
    snippet = " ".join(window_text.split())[:200]
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} [{stage}] {message} | window: {snippet}"
    logger.error(line)
    with open(FAILURES_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


MAX_WINDOW_CHARS = 600
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "1024"))


async def call_llm(window_text: str, user_content: str | None = None) -> tuple[dict, int, int, str]:
    window_text = window_text.strip()[-MAX_WINDOW_CHARS:]
    user_content = user_content or f"DM narration:\n{window_text}"
    system_text = system_prompt()
    try:  # TEMPORARY debug log
        with open(TRANSACTION_PATH, "a", encoding="utf-8") as f:
            f.write(f"===== {time.strftime('%Y-%m-%dT%H:%M:%S%z')} model={os.getenv('MODEL')} "
                    f"max_tokens={MAX_OUTPUT_TOKENS} response_format=json_object =====\n"
                    f"--- SYSTEM ---\n{system_text}\n--- USER ---\n{user_content}\n")
    except OSError:
        pass
    resp = await litellm.acompletion(
        # Read at call time so .env / env changes apply without an import-time snapshot.
        model=os.getenv("MODEL"),
        api_key=os.getenv("LITELLM_API_KEY"),
        api_base=os.getenv("LITELLM_BASE_URL"),
        messages=[
            {"role": "system", "content": [
                {"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}},
            ]},
            {"role": "user", "content": user_content},
        ],
        temperature=1.0,  # the haiku-5-5 model rejects any other value
        max_tokens=MAX_OUTPUT_TOKENS,
        response_format={"type": "json_object"},
        drop_params=True,
        timeout=LLM_TIMEOUT_S,
    )
    content = resp.choices[0].message.content
    try:  # TEMPORARY debug log
        with open(TRANSACTION_PATH, "a", encoding="utf-8") as f:
            f.write(f"--- RAW RESPONSE (finish_reason={resp.choices[0].finish_reason}) ---\n{content!r}\n\n")
    except OSError:
        pass
    usage = getattr(resp, "usage", None)
    tokens_in = int(getattr(usage, "prompt_tokens", 0) or 0)
    tokens_out = int(getattr(usage, "completion_tokens", 0) or 0)
    model = getattr(resp, "model", None) or os.getenv("MODEL") or "(unknown)"
    return parse_cue_json(content), tokens_in, tokens_out, model


@app.post("/cue")
async def cue(req: CueRequest):
    t0 = time.perf_counter()
    prev_mood = last_mood["mood"]
    tokens_in = tokens_out = 0
    model = os.getenv("MODEL") or "(unknown)"
    error = None
    kw = detect_keyword(req.window_text)
    if req.window_text.strip():
        last_window["text"] = req.window_text
    keyword_track = None
    sfx = []
    try:
        if kw:
            kw_moods = keyword_moods(kw)
            custom = keyword_next_custom(kw, restart=True)
            if custom:
                mood = kw_moods[0] if kw_moods else prev_mood
            elif len(kw_moods) > 1:
                data, tokens_in, tokens_out, model = await keyword_llm(kw, kw_moods, req.window_text)
                mood = data["mood"] if data["mood"] in kw_moods else kw_moods[0]
                sfx = data["sfx"]
            else:
                mood = kw_moods[0] if kw_moods else prev_mood
            keyword_track = custom or keyword_mood_track(kw, mood)
        else:
            data, tokens_in, tokens_out, model = await call_llm(req.window_text)
            mood = data["mood"]
            sfx = data["sfx"]
    except Exception as e:  # network, parsing, schema, or timeout: keep playing what was playing
        error = f"{type(e).__name__}: {e}"[:300]
        sfx = []
        if kw:
            kw_moods = keyword_moods(kw)
            mood = kw_moods[0] if kw_moods else prev_mood
            keyword_track = keyword_next_custom(kw, restart=True) or keyword_mood_track(kw, mood)
            log_failure("cue", f"{error}; using keyword '{kw['phrase']}' mood {mood}", req.window_text)
        else:
            log_failure("cue", f"{error}; keeping previous mood {prev_mood}", req.window_text)
            mood = prev_mood
    last_mood["mood"] = mood
    latency_ms = int((time.perf_counter() - t0) * 1000)
    logger.info("cue mood=%s decision_latency_ms=%d tokens_in=%d tokens_out=%d model=%s",
                mood, latency_ms, tokens_in, tokens_out, model)
    return {
        "mood": mood,
        "track_url": keyword_track or pick_track(mood),
        "keyword": kw["phrase"] if kw else None,
        "keyword_id": kw["id"] if kw else None,
        "keyword_track": bool(keyword_track),
        "sfx": sfx,
        "error": error,
        "latency_ms": latency_ms,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "model": model,
    }


@app.post("/log")
async def log_cue(entry: CueLog):
    """Called by the browser after each cue. decision_latency_ms is tap -> LLM response for
    every cue; audio_latency_ms is tap -> audio start, or null when the mood did not change."""
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **entry.model_dump(),
        "est_cost_usd": cost_usd(entry.tokens_in, entry.tokens_out),
    }
    with open(CUES_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return {"ok": True}


@app.get("/stats-data")
async def stats_data():
    cues = read_cues()
    n = len(cues)

    def legacy(c: dict) -> dict | None:
        # Older log lines predate the decision/audio split: treat latency_ms as decision latency.
        if "decision_latency_ms" not in c and isinstance(c.get("latency_ms"), (int, float)):
            c = {**c, "decision_latency_ms": c["latency_ms"], "audio_latency_ms": None,
                 "mood_changed": False}
        return c

    def normalize(c: dict) -> dict:
        decision = c.get("decision_latency_ms")
        c["decision_latency_ms"] = int(decision) if isinstance(decision, (int, float)) else None
        audio = c.get("audio_latency_ms")
        c["audio_latency_ms"] = int(audio) if isinstance(audio, (int, float)) else None
        c["mood_changed"] = bool(c.get("mood_changed"))
        if not c["mood_changed"] and c["audio_latency_ms"] is not None:
            c["mood_changed"] = True  # audio started, so the mood must have changed
        c.setdefault("mood", "")
        c.setdefault("sfx", [])
        c.setdefault("window_text", "")
        return c

    cues = [normalize(x) for x in map(legacy, cues) if x is not None]
    decision = [c["decision_latency_ms"] for c in cues
                if isinstance(c.get("decision_latency_ms"), int)]
    audio = [c["audio_latency_ms"] for c in cues
             if isinstance(c.get("audio_latency_ms"), int)]
    changed = [c for c in cues if c.get("mood_changed")]
    bad_audio = [i for i, c in enumerate(cues) if not c["mood_changed"] and c["audio_latency_ms"] is not None]
    missing_decision = [i for i, c in enumerate(cues) if c["decision_latency_ms"] is None]
    tin = [c.get("tokens_in", 0) or 0 for c in cues]
    tout = [c.get("tokens_out", 0) or 0 for c in cues]
    costs = [c.get("est_cost_usd") or cost_usd(a, b) for c, a, b in zip(cues, tin, tout)]
    avg = lambda xs: sum(xs) / len(xs) if xs else 0
    return {
        "cue_count": n,
        "median_decision_latency_ms": round(percentile(decision, 50), 1),
        "median_audio_latency_ms": round(percentile(audio, 50), 1) if audio else None,
        "decision_latency_cues": len(decision),
        "audio_latency_cues": len(audio),
        "mood_changed_count": len(changed),
        "mood_changed_pct": round(100 * len(changed) / n, 1) if n else 0.0,
        "field_coverage": {
            "decision_latency_ms": len(decision),
            "audio_latency_ms_non_null": len(audio),
            "audio_latency_ms_null": sum(1 for c in cues if c["audio_latency_ms"] is None),
            "mood_changed_bool": len(cues),
            "rows_missing_decision_latency": missing_decision,
            "row_indices_featured_audio_but_not_changed": bad_audio,
        },
        "avg_tokens_in": round(avg(tin), 1),
        "avg_tokens_out": round(avg(tout), 1),
        "avg_cost_per_cue_usd": round(avg(costs), 6),
        "total_cost_usd": round(sum(costs), 6),
        "pricing_usd_per_mtok": {"in": COST_IN_PER_MTOK, "out": COST_OUT_PER_MTOK},
        "recent": list(reversed(cues[-20:])),
    }


@app.get("/stats")
async def stats():
    return FileResponse(os.path.join(STATIC_DIR, "stats.html"))


def read_cues() -> list[dict]:
    if not os.path.exists(CUES_PATH):
        return []
    out = []
    with open(CUES_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def cost_usd(tokens_in: int, tokens_out: int) -> float:
    return (tokens_in or 0) * COST_IN_PER_MTOK / 1e6 + (tokens_out or 0) * COST_OUT_PER_MTOK / 1e6


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


@app.get("/campaigns")
async def campaigns():
    names = list_campaigns()
    return {"campaigns": names, "selected": selected_campaign(), "max_chars": MAX_CAMPAIGN_CHARS,
            "max_name_len": MAX_CAMPAIGN_NAME_LEN}


class CampaignCreate(BaseModel):
    name: str
    text: str


class CampaignSelect(BaseModel):
    name: str


@app.post("/campaigns", status_code=201)
async def create_campaign(req: CampaignCreate):
    name = normalize_mood(req.name)
    text = req.text.strip()
    if not is_valid_campaign_name(name):
        raise HTTPException(400, f"campaign names use letters, numbers, spaces, '-' or '_' "
                                 f"(max {MAX_CAMPAIGN_NAME_LEN} characters)")
    if not text:
        raise HTTPException(400, "campaign text is empty")
    if len(text) > MAX_CAMPAIGN_CHARS:
        raise HTTPException(400, f"campaign text is over {MAX_CAMPAIGN_CHARS} characters")
    if name in list_campaigns():
        raise HTTPException(409, f"campaign '{name}' already exists")
    os.makedirs(CAMPAIGNS_DIR, exist_ok=True)
    try:
        with open(campaign_path(name), "x", encoding="utf-8") as f:  # never overwrite
            f.write(text + "\n")
    except FileExistsError:
        raise HTTPException(409, f"campaign '{name}' already exists")
    logger.info("saved campaign %s (%d chars)", name, len(text))
    return {"name": name, "chars": len(text)}


@app.get("/campaigns/{name}")
async def get_campaign(name: str):
    if name not in list_campaigns():
        raise HTTPException(404, "unknown campaign")
    with open(campaign_path(name), encoding="utf-8") as f:
        return {"name": name, "text": f.read().strip()}


class CampaignUpdate(BaseModel):
    text: str


@app.put("/campaigns/{name}")
async def update_campaign(name: str, req: CampaignUpdate):
    text = req.text.strip()
    if name not in list_campaigns():
        raise HTTPException(404, "unknown campaign")
    if not text:
        raise HTTPException(400, "campaign text is empty")
    if len(text) > MAX_CAMPAIGN_CHARS:
        raise HTTPException(400, f"campaign text is over {MAX_CAMPAIGN_CHARS} characters")
    with open(campaign_path(name), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    if name == selected_campaign():
        reset_llm_cache()
        asyncio.create_task(warm_up())
    logger.info("updated campaign %s (%d chars)", name, len(text))
    return {"name": name, "chars": len(text)}


@app.post("/campaigns/select")
async def select_campaign(req: CampaignSelect):
    name = normalize_mood(req.name)
    if name not in list_campaigns():
        raise HTTPException(404, "unknown campaign")
    if name != selected_campaign():
        os.makedirs(CAMPAIGNS_DIR, exist_ok=True)
        with open(SELECTED_PATH, "w", encoding="utf-8") as f:
            f.write(name)
        reset_llm_cache()
        last_mood["mood"] = DEFAULT_MOOD
        asyncio.create_task(warm_up())
    return {"selected": name}


@app.get("/moods")
async def moods():
    names = list_moods()
    return {"moods": names, "builtin": BUILTIN_MOODS,
            "tracks": {m: track_count(m) for m in names}}


class MoodCreate(BaseModel):
    name: str


@app.post("/moods", status_code=201)
async def create_mood(req: MoodCreate):
    name = normalize_mood(req.name)
    if not is_valid_mood_name(name):
        raise HTTPException(400, f"mood names use letters, numbers, spaces, '-' or '_' "
                                 f"(max {MAX_MOOD_NAME_LEN} characters)")
    if name in list_moods():
        raise HTTPException(409, f"mood '{name}' already exists")
    try:
        os.makedirs(os.path.join(AUDIO_DIR, name))
    except FileExistsError:
        raise HTTPException(409, f"mood '{name}' already exists")
    logger.info("created mood folder audio/%s/", name)
    return {"mood": name, "tracks": 0}


KEYWORDS_DIR = os.path.join(BASE_DIR, "keywords")
KEYWORDS_PATH = os.path.join(KEYWORDS_DIR, "keywords.json")
MAX_KEYWORD_LEN = 80


def load_keywords() -> list[dict]:
    try:
        with open(KEYWORDS_PATH, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def save_keywords(items: list[dict]) -> None:
    os.makedirs(KEYWORDS_DIR, exist_ok=True)
    tmp = KEYWORDS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)
    os.replace(tmp, KEYWORDS_PATH)


def phrase_pattern(phrase: str) -> re.Pattern:
    words = re.findall(r"\w+", phrase.lower())
    return re.compile(r"(?<!\w)" + r"\W+".join(map(re.escape, words)) + r"(?!\w)")


def detect_keyword(text: str) -> dict | None:
    """Most recently spoken keyword in the text (longest phrase wins ties), or None."""
    text = text.lower()
    best, best_key = None, (-1, -1)
    for kw in load_keywords():
        if not re.search(r"\w", kw["phrase"]):
            continue
        last = None
        for last in phrase_pattern(kw["phrase"]).finditer(text):
            pass
        if last and (last.start(), len(kw["phrase"])) > best_key:
            best, best_key = kw, (last.start(), len(kw["phrase"]))
    return best


def keyword_prompt(kw: dict, moods: list[str], narration: str = "") -> str:
    narration = narration.strip()[-MAX_WINDOW_CHARS:]
    context = f"DM narration:\n{narration}\n\n" if narration else ""
    return (f'{context}Keyword detected: "{kw["phrase"]}". The DM set this keyword to take precedence. '
            f'Choose the mood that best fits the narration from this list only: {", ".join(moods)}. '
            f'Return JSON only: {{"mood": str, "sfx": [str]}}.')


async def keyword_llm(kw: dict, moods: list[str], narration: str):
    return await asyncio.wait_for(call_llm("", keyword_prompt(kw, moods, narration)), KEYWORD_LLM_TIMEOUT_S)


def keyword_moods(kw: dict) -> list[str]:
    existing = list_moods()
    return [m for m in kw.get("moods", []) if m in existing]


def keyword_files(kw: dict) -> list[str]:
    folder = os.path.join(KEYWORDS_DIR, kw["id"])
    return [f for f in kw.get("tracks", []) if os.path.isfile(os.path.join(folder, f))]


# Custom tracks played so far per keyword (resets on restart or when the keyword is edited).
keyword_progress: dict[str, int] = {}


def keyword_next_custom(kw: dict, restart: bool = False) -> str | None:
    """Next custom track in the DM's order. Once all have played, only keywords without
    a usable mood keep looping through them; otherwise the caller picks from the moods.
    restart=True (a fresh mention of the keyword) starts the sequence over instead."""
    files = keyword_files(kw)
    if not files:
        return None
    n = keyword_progress.get(kw["id"], 0)
    if n >= len(files) and keyword_moods(kw):
        if not restart:
            return None
        n = 0
    keyword_progress[kw["id"]] = n + 1
    return f"/keyword-audio/{kw['id']}/{files[n % len(files)]}"


def keyword_mood_track(kw: dict, mood: str) -> str | None:
    return pick_track(mood) if mood in keyword_moods(kw) else None


def parse_moods(moods: str) -> list[str]:
    return [m for m in dict.fromkeys(normalize_mood(m) for m in moods.split(",")) if m in list_moods()]


def resolve_tracks(existing: list[str], new_names: list[str], order: str | None) -> list[tuple[str, int | None]]:
    """Final track order as (existing filename, None) or ("", index into new uploads).

    `order` is a JSON list of "e:<filename>" / "n:<upload index>"; existing tracks left
    out are removed, uploads left out are appended."""
    if order is None:
        return [(e, None) for e in existing] + [("", i) for i in range(len(new_names))]
    try:
        tokens = json.loads(order)
        assert isinstance(tokens, list)
    except (ValueError, AssertionError):
        raise HTTPException(400, "invalid track order")
    result, seen = [], set()
    for t in tokens:
        if not isinstance(t, str) or t in seen:
            raise HTTPException(400, "invalid track order")
        seen.add(t)
        if t.startswith("e:") and t[2:] in existing:
            result.append((t[2:], None))
        elif t.startswith("n:") and t[2:].isdigit() and int(t[2:]) < len(new_names):
            result.append(("", int(t[2:])))
        else:
            raise HTTPException(400, "invalid track order")
    result += [("", i) for i in range(len(new_names)) if f"n:{i}" not in seen]
    return result


async def save_keyword(kid: str | None, phrase: str, moods: str, files: list[UploadFile], order: str | None):
    phrase = " ".join(phrase.split())
    files = [f for f in files if f.filename]
    folder = None
    written: list[str] = []
    try:
        if not phrase or not re.search(r"\w", phrase) or len(phrase) > MAX_KEYWORD_LEN:
            raise HTTPException(400, f"keyword must contain letters/numbers (max {MAX_KEYWORD_LEN} characters)")
        items = load_keywords()
        current = next((k for k in items if k["id"] == kid), None) if kid else None
        if kid and not current:
            raise HTTPException(404, "unknown keyword")
        if any(k["phrase"].lower() == phrase.lower() and k["id"] != kid for k in items):
            raise HTTPException(409, f"keyword '{phrase}' already exists")
        for f in files:
            if not safe_track_name(f.filename).lower().endswith(AUDIO_EXTS):
                raise HTTPException(400, f"unsupported file type; use one of: {', '.join(AUDIO_EXTS)}")
        chosen = parse_moods(moods)
        plan = resolve_tracks(current.get("tracks", []) if current else [], [f.filename for f in files], order)
        if not chosen and not plan:
            raise HTTPException(400, "pick at least one mood or upload a track")
        new_id = kid or f"{int(time.time() * 1000)}"
        folder = os.path.join(KEYWORDS_DIR, new_id)
        created_folder = not os.path.isdir(folder)
        try:
            if files:
                os.makedirs(folder, exist_ok=True)
            saved = {}
            for i, f in enumerate(files):
                saved[i] = await asyncio.to_thread(write_upload, f.file, folder, safe_track_name(f.filename))
                written.append(saved[i])
        except BaseException:
            for name in written:
                try:
                    os.remove(os.path.join(folder, name))
                except OSError:
                    pass
            if created_folder:
                shutil.rmtree(folder, ignore_errors=True)
            raise
        tracks = [e if i is None else saved[i] for e, i in plan]
    finally:
        for f in files:
            await f.close()
    kw = {"id": new_id, "phrase": phrase, "moods": chosen, "tracks": tracks}
    save_keywords([kw if k["id"] == new_id else k for k in items] if current else items + [kw])
    if current:
        for name in set(current.get("tracks", [])) - set(tracks):
            try:
                os.remove(os.path.join(folder, os.path.basename(name)))
            except OSError:
                pass
        keyword_progress.pop(new_id, None)
    logger.info("%s keyword '%s' moods=%s tracks=%d", "updated" if current else "created", phrase, chosen, len(tracks))
    return kw


@app.get("/keywords")
async def get_keywords():
    return {"keywords": load_keywords()}


@app.post("/keywords", status_code=201)
async def create_keyword(phrase: str = Form(...), moods: str = Form(""), order: str | None = Form(None),
                         files: list[UploadFile] = File(default=[])):
    return await save_keyword(None, phrase, moods, files, order)


@app.get("/keywords/{kid}/next")
async def next_keyword_track(kid: str):
    """Called when a keyword track finishes: next custom track, then random from its moods."""
    kw = next((k for k in load_keywords() if k["id"] == kid), None)
    if not kw:
        raise HTTPException(404, "unknown keyword")
    url = keyword_next_custom(kw)
    moods = [m for m in keyword_moods(kw) if track_files(m)]
    mood = random.choice(moods) if moods else last_mood["mood"]
    if not url and len(moods) > 1 and last_window["text"].strip():
        try:
            data, *_ = await keyword_llm(kw, moods, last_window["text"])
            if data["mood"] in moods:
                mood = data["mood"]
        except Exception as e:  # keep the random mood chosen above so the music never stops
            log_failure("keyword-next", f"{type(e).__name__}: {e}"[:300] + f"; random mood {mood} for '{kw['phrase']}'",
                        last_window["text"])
    if not url and moods:
        url = pick_track(mood)
    if url and moods and url.startswith("/keyword-audio/"):
        mood = keyword_moods(kw)[0]
    last_mood["mood"] = mood
    return {"mood": mood, "track_url": url}


@app.put("/keywords/{kid}")
async def update_keyword(kid: str, phrase: str = Form(...), moods: str = Form(""), order: str | None = Form(None),
                         files: list[UploadFile] = File(default=[])):
    return await save_keyword(kid, phrase, moods, files, order)


@app.delete("/keywords/{kid}")
async def delete_keyword(kid: str):
    items = load_keywords()
    if not any(k["id"] == kid for k in items):
        raise HTTPException(404, "unknown keyword")
    save_keywords([k for k in items if k["id"] != kid])
    keyword_progress.pop(kid, None)
    shutil.rmtree(os.path.join(KEYWORDS_DIR, os.path.basename(kid)), ignore_errors=True)
    return {"deleted": kid}


@app.get("/track/{mood}")
async def track(mood: str):
    if mood not in list_moods():
        raise HTTPException(404, "unknown mood")
    return {"mood": mood, "track_url": pick_track(mood)}


def safe_track_name(filename: str) -> str:
    base = UNSAFE_FILENAME_CHARS.sub("_", os.path.basename(filename or "")).strip(" .")
    stem, ext = os.path.splitext(base)
    return f"{stem[:120].strip() or 'track'}{ext.lower()}"


def write_upload(src, folder: str, name: str) -> str:
    """Write the upload without overwriting an existing file; returns the saved filename."""
    stem, ext = os.path.splitext(name)
    written = 0
    for n in range(1, 1000):
        candidate = name if n == 1 else f"{stem} ({n}){ext}"
        path = os.path.join(folder, candidate)
        try:
            dst = open(path, "xb")
        except FileExistsError:
            src.seek(0)
            written = 0
            continue
        try:
            with dst:
                while chunk := src.read(1024 * 1024):
                    written += len(chunk)
                    if written > MAX_UPLOAD_BYTES:
                        raise HTTPException(413, f"file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit")
                    dst.write(chunk)
        except BaseException:
            os.remove(path)
            raise
        return candidate
    raise HTTPException(409, "could not find a free filename")


@app.post("/upload")
async def upload(file: UploadFile = File(...), mood: str = Form(...)):
    mood = normalize_mood(mood)
    if mood not in list_moods():
        raise HTTPException(400, f"unknown mood '{mood}'; create it first or pick an existing one")
    name = safe_track_name(file.filename)
    if not name.lower().endswith(AUDIO_EXTS):
        raise HTTPException(400, f"unsupported file type; use one of: {', '.join(AUDIO_EXTS)}")
    folder = os.path.join(AUDIO_DIR, mood)
    os.makedirs(folder, exist_ok=True)
    try:
        saved = await asyncio.to_thread(write_upload, file.file, folder, name)
    except HTTPException:
        raise
    finally:
        await file.close()
    logger.info("uploaded %s -> audio/%s/", saved, mood)
    return {"mood": mood, "filename": saved, "track_url": f"/audio/{mood}/{saved}",
            "track_count": track_count(mood)}


def track_files(mood: str) -> list[str]:
    folder = os.path.join(AUDIO_DIR, mood)
    if not os.path.isdir(folder):
        return []
    return sorted(
        f for f in os.listdir(folder)
        if f.lower().endswith(AUDIO_EXTS) and os.path.isfile(os.path.join(folder, f))
    )


def track_count(mood: str) -> int:
    return len(track_files(mood))


@app.get("/moods/{mood}/tracks")
async def get_mood_tracks(mood: str):
    if mood not in list_moods():
        raise HTTPException(404, "unknown mood")
    return {"mood": mood, "tracks": track_files(mood)}


@app.delete("/moods/{mood}/tracks/{filename}")
async def delete_mood_track(mood: str, filename: str):
    if mood not in list_moods():
        raise HTTPException(404, "unknown mood")
    # Only names that track_files() lists are accepted, so paths can't escape the folder.
    if filename not in track_files(mood):
        raise HTTPException(404, "unknown track")
    try:
        os.remove(os.path.join(AUDIO_DIR, mood, filename))
    except FileNotFoundError:
        raise HTTPException(404, "unknown track")
    logger.info("removed audio/%s/%s", mood, filename)
    return {"mood": mood, "deleted": filename, "track_count": track_count(mood)}


def pick_track(mood: str) -> str | None:
    files = track_files(mood)
    return f"/audio/{mood}/{files[random.randrange(len(files))]}" if files else None


# ---------- Item forge: regions, shopkeeps, dungeon histories, classes, item generation ----------

FORGE_PATH = os.path.join(BASE_DIR, "forge.json")
FORGE_KINDS = ("regions", "shopkeeps", "histories", "classes")
FORGE_MODES = ("shop", "dungeon", "reward")
MAX_FORGE_NAME_LEN = 60
MAX_FORGE_NOTES = 2000
MAX_ITEMS_PER_REQUEST = 10
ITEM_LLM_TIMEOUT_S = float(os.getenv("ITEM_LLM_TIMEOUT_S", "60"))
RARITIES = ("common", "uncommon", "rare", "very rare", "legendary", "artifact")
DEFAULT_CLASSES = {
    "Barbarian": "Primal warrior fueled by rage. Strength-based heavy hitter with great weapons, light or medium "
                 "armor and high HP; values toughness and raw power over finesse.",
    "Bard": "Charismatic performer whose music and words weave magic. Support caster and skill expert; uses "
            "instruments, light armor and rapiers; inspiration, enchantment and lore.",
    "Cleric": "Divine champion channeling a deity's power. Wisdom caster, healer and support in medium armor "
              "with a shield and holy symbol; their domain shapes their focus.",
    "Druid": "Keeper of nature who wields primal magic and shapeshifts with Wild Shape. Wisdom caster who avoids "
             "metal armor; wooden staves, herbs and natural foci.",
    "Fighter": "Master of weapons and armor. Versatile martial combatant in any armor with any weapon; extra "
               "attacks and Action Surge; may be a tactician, archer or knight.",
    "Monk": "Disciplined martial artist harnessing ki. Unarmed strikes and simple weapons, no armor; fast and "
            "agile, Dexterity and Wisdom; values focus and mobility.",
    "Paladin": "Holy warrior bound by a sacred oath. Heavy armor, martial weapons, Divine Smite, auras and "
               "healing; Strength and Charisma; their oath defines their ideals.",
    "Ranger": "Wilderness hunter and tracker. Bows or two weapons, medium armor, favored terrain and foes, "
              "light nature magic; Dexterity and Wisdom.",
    "Rogue": "Cunning expert in stealth, skills and precision. Sneak Attack with finesse or ranged weapons, "
             "light armor and thieves' tools; Dexterity; traps, tricks and infiltration.",
    "Sorcerer": "Innate spellcaster with magic in their blood. Charisma caster who reshapes spells with "
                "Metamagic; little armor; draconic, wild or other sorcerous origins.",
    "Warlock": "Wielder of magic granted by a pact with an otherworldly patron. Charisma caster with Eldritch "
               "Blast and invocations; pact weapons, tomes or familiars.",
    "Wizard": "Scholarly arcane caster who learns spells from a spellbook. Intelligence caster, no armor; "
              "staves, wands, scrolls, components and arcane knowledge.",
}


def new_forge_id() -> str:
    return f"{int(time.time() * 1000)}{random.randrange(1000):03d}"


def default_forge() -> dict:
    return {"regions": [], "shopkeeps": [], "histories": [],
            "classes": [{"id": f"class-{n.lower()}", "name": n, "notes": t, "builtin": True}
                        for n, t in DEFAULT_CLASSES.items()]}


def load_forge() -> dict:
    try:
        with open(FORGE_PATH, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError
    except (OSError, ValueError):
        return default_forge()
    return {k: [x for x in data.get(k, []) if isinstance(x, dict) and "id" in x] for k in FORGE_KINDS}


def save_forge(data: dict) -> None:
    tmp = FORGE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, FORGE_PATH)


class ForgeEntry(BaseModel):
    name: str = ""
    notes: str = ""
    region_id: str | None = None  # shopkeeps only


def clean_forge_entry(kind: str, req: ForgeEntry, data: dict, eid: str | None) -> dict:
    name = " ".join(req.name.split())
    notes = req.notes.strip()
    if len(notes) > MAX_FORGE_NOTES:
        raise HTTPException(400, f"notes are over {MAX_FORGE_NOTES} characters")
    if kind == "histories":
        if not notes:
            raise HTTPException(400, "history notes are empty")
        return {"notes": notes}
    if not name or len(name) > MAX_FORGE_NAME_LEN:
        raise HTTPException(400, f"name is required (max {MAX_FORGE_NAME_LEN} characters)")
    if any(x["name"].lower() == name.lower() and x["id"] != eid for x in data[kind]):
        raise HTTPException(409, f"'{name}' already exists")
    entry = {"name": name, "notes": notes}
    if kind == "shopkeeps":
        if req.region_id and not any(r["id"] == req.region_id for r in data["regions"]):
            raise HTTPException(400, "unknown region")
        entry["region_id"] = req.region_id or None
    return entry


def check_kind(kind: str) -> None:
    if kind not in FORGE_KINDS:
        raise HTTPException(404, "unknown forge list")


@app.get("/forge")
async def get_forge():
    return {**load_forge(), "max_items": MAX_ITEMS_PER_REQUEST, "max_notes": MAX_FORGE_NOTES,
            "max_name_len": MAX_FORGE_NAME_LEN}


@app.post("/forge/{kind}", status_code=201)
async def create_forge_entry(kind: str, req: ForgeEntry):
    check_kind(kind)
    data = load_forge()
    entry = {"id": new_forge_id(), **clean_forge_entry(kind, req, data, None)}
    data[kind].append(entry)
    save_forge(data)
    return entry


@app.put("/forge/{kind}/{eid}")
async def update_forge_entry(kind: str, eid: str, req: ForgeEntry):
    check_kind(kind)
    data = load_forge()
    current = next((x for x in data[kind] if x["id"] == eid), None)
    if not current:
        raise HTTPException(404, "unknown entry")
    current.update(clean_forge_entry(kind, req, data, eid))
    save_forge(data)
    return current


@app.delete("/forge/{kind}/{eid}")
async def delete_forge_entry(kind: str, eid: str):
    check_kind(kind)
    data = load_forge()
    if not any(x["id"] == eid for x in data[kind]):
        raise HTTPException(404, "unknown entry")
    data[kind] = [x for x in data[kind] if x["id"] != eid]
    if kind == "regions":
        for s in data["shopkeeps"]:
            if s.get("region_id") == eid:
                s["region_id"] = None
    save_forge(data)
    return {"deleted": eid}


class ItemRequest(BaseModel):
    mode: str
    count: int = 1
    region_id: str | None = None
    shopkeep_id: str | None = None
    history_id: str | None = None
    class_id: str | None = None
    rarity_weights: dict[str, float] | None = None  # relative odds per rarity; None = model's choice


def roll_rarities(weights: dict[str, float] | None, count: int) -> list[str] | None:
    """One rarity per item, drawn from the DM's relative weights."""
    if weights is None:
        return None
    clean = {}
    for name, w in weights.items():
        name = " ".join(str(name).lower().split())
        if name not in RARITIES:
            raise HTTPException(400, f"unknown rarity '{name}'")
        if not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0:
            raise HTTPException(400, f"rarity weight for '{name}' must be a non-negative number")
        if w > 0:
            clean[name] = float(w)
    if not clean:
        raise HTTPException(400, "enable at least one rarity with a rate above 0")
    rolled = random.choices(list(clean), weights=list(clean.values()), k=count)
    return sorted(rolled, key=RARITIES.index)


MODE_BRIEFS = {
    "shop": "Items stocked for sale in a shop. Mostly practical gear, consumables and common/uncommon magic "
            "items unless the context or the required rarities say otherwise. Give each a fair asking price in gp.",
    "dungeon": "Loot discovered in a dungeon: treasure, relics, and gear left behind by former inhabitants. "
               "Items may be ancient, damaged, strange or cursed, and should hint at the place's past. "
               "Give an estimated value in gp.",
    "reward": "A reward granted to a party member for a deed or quest. It should be exciting, useful in play "
              "and feel earned. Give an estimated value in gp.",
}


def find_entry(data: dict, kind: str, eid: str | None) -> dict | None:
    if not eid:
        return None
    entry = next((x for x in data[kind] if x["id"] == eid), None)
    if not entry:
        raise HTTPException(400, f"unknown {kind[:-1] if kind != 'histories' else 'history'}")
    return entry


def item_prompt(req: ItemRequest, data: dict, rarities: list[str] | None) -> tuple[str, dict]:
    region = find_entry(data, "regions", req.region_id)
    parts = [f"Generate exactly {req.count} D&D 5e item(s).", f"Context: {MODE_BRIEFS[req.mode]}"]
    used = {"region": region["name"] if region else None}
    if req.mode == "shop" and (keep := find_entry(data, "shopkeeps", req.shopkeep_id)):
        parts.append(f"Shopkeep: {keep['name']}. {keep['notes'] or ''}".strip() +
                     " Let their personality, trade and tastes shape what they sell and how it is described.")
        used["shopkeep"] = keep["name"]
    if req.mode == "dungeon" and (hist := find_entry(data, "histories", req.history_id)):
        parts.append(f"Dungeon history: {hist['notes']} Items should reflect this history.")
        used["history"] = hist["notes"][:60]
    if req.mode == "reward" and (cls := find_entry(data, "classes", req.class_id)):
        parts.append(f"Recipient's class: {cls['name']}. {cls['notes'] or ''}".strip() +
                     " Tailor the items so this class would use and value them.")
        used["class"] = cls["name"]
    if region:
        parts.append(f"Region: {region['name']}. {region['notes'] or ''}".strip() +
                     " Items should feel native to this region (materials, culture, style, local dangers).")
    if rarities:
        parts.append("Required rarities, in this order (item power must match its D&D 5e rarity): " +
                     ", ".join(f"item {i + 1}: {r}" for i, r in enumerate(rarities)) + ".")
    parts.append('Return JSON only: {"items": [{"name": str, "type": str, "rarity": one of ' +
                 ", ".join(RARITIES) + ', "attunement": bool, "value_gp": number, '
                 '"description": str (2-4 sentences: look, effect/mechanics, a hook)}]}')
    return "\n".join(parts), used


def item_system_prompt() -> str:
    try:
        with open(campaign_path(selected_campaign()), encoding="utf-8") as f:
            campaign = re.sub(r"\n{3,}", "\n\n", f.read().strip())
    except OSError:
        campaign = "(none provided)"
    return ("You are a quartermaster and loot designer for a D&D 5e campaign. You invent flavorful, "
            "balanced, playable items. Respond with ONLY compact JSON, no markdown or commentary.\n\n"
            "Campaign context:\n" + campaign)


def parse_items(content: str, count: int, rarities: list[str] | None = None) -> list[dict]:
    text = (content or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in response")
    data = json.loads(text[start:end + 1])
    raw = data.get("items") if isinstance(data, dict) else None
    if not isinstance(raw, list):
        raise ValueError("response has no items list")
    items = []
    for it in raw[:count]:
        if not isinstance(it, dict) or not str(it.get("name", "")).strip():
            continue
        rarity = " ".join(str(it.get("rarity", "")).lower().split())
        value = it.get("value_gp")
        items.append({
            "name": str(it["name"]).strip()[:100],
            "type": str(it.get("type", "")).strip()[:60],
            "rarity": rarities[len(items)] if rarities else rarity if rarity in RARITIES else "common",
            "attunement": bool(it.get("attunement")),
            "value_gp": value if isinstance(value, (int, float)) and value >= 0 else None,
            "description": str(it.get("description", "")).strip()[:1200],
        })
    if not items:
        raise ValueError("no valid items in response")
    return items


@app.post("/generate-items")
async def generate_items(req: ItemRequest):
    if req.mode not in FORGE_MODES:
        raise HTTPException(400, "mode must be shop, dungeon or reward")
    if not 1 <= req.count <= MAX_ITEMS_PER_REQUEST:
        raise HTTPException(400, f"count must be 1-{MAX_ITEMS_PER_REQUEST}")
    rarities = roll_rarities(req.rarity_weights, req.count)
    user_content, used = item_prompt(req, load_forge(), rarities)
    t0 = time.perf_counter()
    try:
        resp = await litellm.acompletion(
            model=os.getenv("MODEL"),
            api_key=os.getenv("LITELLM_API_KEY"),
            api_base=os.getenv("LITELLM_BASE_URL"),
            messages=[{"role": "system", "content": item_system_prompt()},
                      {"role": "user", "content": user_content}],
            temperature=1.0,
            max_tokens=max(MAX_OUTPUT_TOKENS, 500 * req.count + 500),
            response_format={"type": "json_object"},
            drop_params=True,
            timeout=ITEM_LLM_TIMEOUT_S,
        )
        items = parse_items(resp.choices[0].message.content, req.count, rarities)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"[:300]
        log_failure("items", error, user_content)
        raise HTTPException(502, f"item generation failed: {error}")
    usage = getattr(resp, "usage", None)
    return {"mode": req.mode, "items": items, "context": used,
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "tokens_in": int(getattr(usage, "prompt_tokens", 0) or 0),
            "tokens_out": int(getattr(usage, "completion_tokens", 0) or 0)}


os.makedirs(KEYWORDS_DIR, exist_ok=True)
os.makedirs(AUDIO_DIR, exist_ok=True)
app.mount("/keyword-audio", StaticFiles(directory=KEYWORDS_DIR), name="keyword-audio")
app.mount("/audio", StaticFiles(directory=AUDIO_DIR), name="audio")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8787"))
    uvicorn.run("app:app", host="127.0.0.1", port=port, reload=True)
