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
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "80"))


async def call_llm(window_text: str, user_content: str | None = None) -> tuple[dict, int, int, str]:
    window_text = window_text.strip()[-MAX_WINDOW_CHARS:]
    user_content = user_content or f"DM narration:\n{window_text}"
    resp = await litellm.acompletion(
        # Read at call time so .env / env changes apply without an import-time snapshot.
        model=os.getenv("MODEL"),
        api_key=os.getenv("LITELLM_API_KEY"),
        api_base=os.getenv("LITELLM_BASE_URL"),
        messages=[
            {"role": "system", "content": [
                {"type": "text", "text": system_prompt(), "cache_control": {"type": "ephemeral"}},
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
    # Keyword detection runs before the LLM; a hit replaces the buffer text sent to the AI.
    kw = detect_keyword(req.window_text)
    keyword_track = None
    try:
        if kw:
            allowed = [m for m in kw["moods"] if m in list_moods()] or [DEFAULT_MOOD]
            data, tokens_in, tokens_out, model = await call_llm("", keyword_prompt(kw, allowed))
            mood = data["mood"] if data["mood"] in allowed else allowed[0]
            keyword_track = pick_keyword_track(kw)
        else:
            data, tokens_in, tokens_out, model = await call_llm(req.window_text)
            mood = data["mood"]
        sfx = data["sfx"]
    except Exception as e:  # network, parsing, schema, or timeout: keep playing what was playing
        error = f"{type(e).__name__}: {e}"[:300]
        if kw:
            mood = next((m for m in kw["moods"] if m in list_moods()), DEFAULT_MOOD)
            keyword_track = pick_keyword_track(kw)
            log_failure("cue", f"{error}; using keyword '{kw['phrase']}' mood {mood}", req.window_text)
        else:
            log_failure("cue", f"{error}; keeping previous mood {prev_mood}", req.window_text)
            mood = prev_mood
        sfx = []
    last_mood["mood"] = mood
    latency_ms = int((time.perf_counter() - t0) * 1000)
    logger.info("cue mood=%s decision_latency_ms=%d tokens_in=%d tokens_out=%d model=%s",
                mood, latency_ms, tokens_in, tokens_out, model)
    return {
        "mood": mood,
        "track_url": keyword_track or pick_track(mood),
        "keyword": kw["phrase"] if kw else None,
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


def keyword_prompt(kw: dict, moods: list[str]) -> str:
    return (f'Keyword detected: "{kw["phrase"]}". The DM set this keyword to take precedence. '
            f'Choose the mood from this list only: {", ".join(moods)}. '
            f'Return JSON only: {{"mood": str, "sfx": [str]}}.')


def pick_keyword_track(kw: dict) -> str | None:
    folder = os.path.join(KEYWORDS_DIR, kw["id"])
    files = [f for f in kw.get("tracks", []) if os.path.isfile(os.path.join(folder, f))]
    return f"/keyword-audio/{kw['id']}/{random.choice(files)}" if files else None


@app.get("/keywords")
async def get_keywords():
    return {"keywords": load_keywords()}


@app.post("/keywords", status_code=201)
async def create_keyword(phrase: str = Form(...), moods: str = Form(""),
                         files: list[UploadFile] = File(default=[])):
    phrase = " ".join(phrase.split())
    files = [f for f in files if f.filename]
    try:
        if not phrase or not re.search(r"\w", phrase) or len(phrase) > MAX_KEYWORD_LEN:
            raise HTTPException(400, f"keyword must contain letters/numbers (max {MAX_KEYWORD_LEN} characters)")
        chosen = [m for m in dict.fromkeys(normalize_mood(m) for m in moods.split(",")) if m in list_moods()]
        if not chosen and not files:
            raise HTTPException(400, "pick at least one mood or upload a track")
        items = load_keywords()
        if any(k["phrase"].lower() == phrase.lower() for k in items):
            raise HTTPException(409, f"keyword '{phrase}' already exists")
        for f in files:
            if not safe_track_name(f.filename).lower().endswith(AUDIO_EXTS):
                raise HTTPException(400, f"unsupported file type; use one of: {', '.join(AUDIO_EXTS)}")
        kid = f"{int(time.time() * 1000)}"
        folder = os.path.join(KEYWORDS_DIR, kid)
        saved = []
        try:
            if files:
                os.makedirs(folder)
            for f in files:
                saved.append(await asyncio.to_thread(write_upload, f.file, folder, safe_track_name(f.filename)))
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
    finally:
        for f in files:
            await f.close()
    # Tracks-only keywords still need a mood for the indicator.
    kw = {"id": kid, "phrase": phrase, "moods": chosen or [DEFAULT_MOOD], "tracks": saved}
    save_keywords(items + [kw])
    logger.info("created keyword '%s' moods=%s tracks=%d", phrase, kw["moods"], len(saved))
    return kw


@app.delete("/keywords/{kid}")
async def delete_keyword(kid: str):
    items = load_keywords()
    if not any(k["id"] == kid for k in items):
        raise HTTPException(404, "unknown keyword")
    save_keywords([k for k in items if k["id"] != kid])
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


def pick_track(mood: str) -> str | None:
    files = track_files(mood)
    return f"/audio/{mood}/{files[random.randrange(len(files))]}" if files else None


os.makedirs(KEYWORDS_DIR, exist_ok=True)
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
