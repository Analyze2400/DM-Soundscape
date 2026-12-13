import asyncio
import json
import logging
import math
import os
import random
import re
import time
from contextlib import asynccontextmanager

import litellm
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv()

logger = logging.getLogger("dm_soundscape")

@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Every launch starts with an empty failure log.
    with open(FAILURES_PATH, "w", encoding="utf-8"):
        pass
    yield


app = FastAPI(title="DM Soundscape", lifespan=lifespan)

BASE_DIR = os.path.dirname(__file__)
STATIC_DIR = os.path.join(BASE_DIR, "static")
AUDIO_DIR = os.path.join(BASE_DIR, "audio")
CUES_PATH = os.path.join(BASE_DIR, "cues.jsonl")
CAMPAIGN_PATH = os.path.join(BASE_DIR, "campaign.md")
FAILURES_PATH = os.path.join(BASE_DIR, "failures.log")

MOODS = ["calm", "tense", "combat", "mystery", "tavern", "horror", "triumph"]
AUDIO_EXTS = (".mp3", ".ogg", ".wav", ".m4a", ".flac", ".opus")

MODEL = os.getenv("MODEL", "")
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "20"))
DEFAULT_SCENE = "The world holds its breath for a moment."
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
    scene: str = ""
    sfx: list[str] = []
    mood_changed: bool = False
    decision_latency_ms: int = 0
    audio_latency_ms: int | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    model: str = ""


last_mood = {"mood": DEFAULT_MOOD}


def system_prompt() -> str:
    with open(CAMPAIGN_PATH, encoding="utf-8") as f:
        campaign = f.read().strip()
    return (
        "You are the score-keeper for a tabletop RPG. You pick background music mood and write "
        "short atmospheric scene captions from the Dungeon Master's narration.\n\n"
        "Given the last few seconds of DM narration, respond with JSON ONLY (no markdown, no "
        'commentary) of the form: {"mood": <one of ' + ", ".join(MOODS) + '>, '
        '"scene": <a NEW one or two sentence atmospheric caption in present tense, not a copy '
        'of the narration, no DM-only secrets>, "sfx": [<short sound effect names>]}.\n\n'
        "Scene captions are shown to players: never reveal DM-only secrets, never repeat the "
        "narration verbatim, and never invent player decisions.\n\n"
        "Campaign context:\n" + campaign
    )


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
    if not isinstance(mood, str) or mood.strip().lower() not in MOODS:
        raise ValueError(f"invalid mood: {mood!r}")
    scene = data.get("scene")
    sfx = data.get("sfx")
    return {
        "mood": mood.strip().lower(),
        "scene": scene.strip()[:400] if isinstance(scene, str) else "",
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


def fallback_scene(mood: str) -> str:
    return SCENES.get(mood, DEFAULT_SCENE)


SCENES = {
    "calm": "The road stretches on, quiet and patient, under a wide sky.",
    "tense": "Shadows press close, and every sound feels too loud.",
    "combat": "Steel meets steel, and there is no time left to think.",
    "mystery": "Something unseen stirs in the half-light.",
    "tavern": "Warm lamplight and low murmur fill the room, trouble kept at arm's length.",
    "horror": "A cold that has nothing to do with the weather seeps under the skin.",
    "triumph": "For a moment, the tide turns, and hope burns bright.",
}


def call_llm(window_text: str) -> tuple[dict, int, int, str]:
    resp = litellm.completion(
        # Read at call time so .env / env changes apply without an import-time snapshot.
        model=os.getenv("MODEL"),
        api_key=os.getenv("LITELLM_API_KEY"),
        api_base=os.getenv("LITELLM_BASE_URL"),
        messages=[
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": f"Last few seconds of DM narration:\n{window_text}"},
        ],
        temperature=1.0,  # the haiku-5-5 model rejects any other value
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
    try:
        data, tokens_in, tokens_out, model = await asyncio.to_thread(call_llm, req.window_text)
        if not data["scene"]:
            raise ValueError("empty scene")
        mood, scene = data["mood"], data["scene"]
        sfx = data["sfx"]
    except Exception as e:  # network, parsing, schema, or timeout: keep playing what was playing
        error = f"{type(e).__name__}: {e}"[:300]
        log_failure("cue", f"{error}; keeping previous mood {prev_mood}", req.window_text)
        mood, scene, sfx = prev_mood, fallback_scene(prev_mood), []
    last_mood["mood"] = mood
    latency_ms = int((time.perf_counter() - t0) * 1000)
    logger.info("cue mood=%s decision_latency_ms=%d tokens_in=%d tokens_out=%d model=%s",
                mood, latency_ms, tokens_in, tokens_out, model)
    return {
        "mood": mood,
        "track_url": pick_track(mood),
        "scene": scene,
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
        c.setdefault("scene", "")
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


@app.get("/moods")
async def moods():
    return {"moods": MOODS, "tracks": {m: track_count(m) for m in MOODS}}


@app.get("/track/{mood}")
async def track(mood: str):
    if mood not in MOODS:
        raise HTTPException(404, "unknown mood")
    return {"mood": mood, "track_url": pick_track(mood)}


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


app.mount("/audio", StaticFiles(directory=AUDIO_DIR), name="audio")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8787"))
    uvicorn.run("app:app", host="127.0.0.1", port=port, reload=True)
