# DM Soundscape

A single-page web app for tabletop DMs: the browser transcribes the table continuously, and
when you tap **FLASHBACK** (button or `SPACE`) the last few seconds of narration go to an LLM
that picks a mood and sound effects — then the matching music crossfades in.

FastAPI backend, vanilla JS frontend, no build step.

## Requirements

- Python 3.10+
- **Chrome or Edge** — the frontend uses the Web Speech API (`SpeechRecognition`), which
  Firefox and Safari do not implement. The page shows a clear status message if it is missing.
- A microphone (the browser asks for permission on load).
- A LiteLLM model endpoint — an [LiteLLM proxy](https://docs.litellm.ai/docs/proxy/quick_start)
  or any OpenAI-compatible gateway.

## Run

Create a `.env` first (see [Configuration](#configuration)). The server starts on
**http://localhost:8787**.

### macOS

```bash
./run.sh
```

`run.sh` creates `.venv` if needed, installs `requirements.txt`, and starts the server.
If it isn't executable, run `chmod +x run.sh` once. Python 3.10+ is available via
`brew install python` or python.org.

Or manually:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

### Windows

`run.sh` is a bash script, so use PowerShell (or Command Prompt) instead. Install Python 3.10+
from python.org and tick **Add python.exe to PATH**.

PowerShell:

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

If activation is blocked, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first.

Command Prompt:

```bat
py -3 -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
python app.py
```

Alternatively, run `./run.sh` from Git Bash or WSL.

Open <http://localhost:8787> in Chrome and allow microphone access. Use `localhost` — the
Web Speech API and `getUserMedia` require a secure context, so a plain network IP will not work.

## Configuration

Copy the settings you need into `.env` (loaded via `python-dotenv`). Only `MODEL` and the API
key matter; everything else has a default.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MODEL` | `""` | LiteLLM model string, `<provider>/<model-id>` — e.g. `openai/external/haiku-5-5` |
| `LITELLM_BASE_URL` | `""` | Proxy / OpenAI-compatible base URL (read by the LLM call) |
| `LITELLM_API_KEY` | `""` | Key for that base URL |
| `OPENAI_BASE_URL` | — | Alternative to `LITELLM_BASE_URL` |
| `OPENAI_API_KEY` | — | Alternative to `LITELLM_API_KEY` |
| `COST_IN_PER_MTOK` | `0.15` | USD per 1M input tokens, for `/stats` cost estimates |
| `COST_OUT_PER_MTOK` | `0.60` | USD per 1M output tokens |
| `PORT` | `8787` | Server port |

The provider prefix in `MODEL` is required: use `openai/<id>` for an OpenAI-compatible proxy.
List the IDs your proxy offers with:

```bash
curl -H "Authorization: Bearer $LITELLM_API_KEY" "$LITELLM_BASE_URL/v1/models"
```

`.env` is gitignored — never commit keys.

## Usage

- **First-run guide** — on the first visit, a pop-up offers a step-by-step guide. It covers how Flashback
  works and every main control, and asks you to do a few things yourself: upload a track to a mood, press
  Flashback, create a keyword and forge an item. You can skip any of these, and Escape or **×** ends the guide.
  Reopen it any time with **? Guide** in the header. Whether you've answered the pop-up is stored in
  `localStorage` (`dmSoundscapeTourSeen`); remove that key to see the pop-up again.
- **Buffer** — the last 15 seconds of final transcript, timestamped, shown live on screen.
- **Listening pill** (header) — click (or Enter/Space) to stop the browser's speech recognition; click again to resume.
  Interim (not-yet-final) words appear in grey and are not sent.
- **Clear buffer** — empties the rolling buffer immediately (works while listening or paused).
- **Window slider** — how much of the buffer a Flashback sends (5–15 s, default 12 s).
- **FLASHBACK / `SPACE`** — sends the window text to the backend, gets back mood/sfx,
  and plays the new track. Debounced to one cue per 2 s, and a cue
  already in flight blocks another.
- **Mood buttons** — manual override, no LLM call.
- **Pause music / Resume music** — fades the current track out over 1.5 s, then pauses it. Resume cancels a fade still in progress. Pressing Flashback while paused resumes the music: the new mood's track fades in, or the current track resumes if the mood is unchanged.
- **Edit moods (✎ next to Moods)** — lists the tracks in each mood folder; **×** removes a track (deletes the file from `audio/<mood>/`) after a confirmation.
- **Volume slider**, **now-playing** display, **cue log**, and a latency readout splitting
  decision time (tap → LLM response) from audio time (tap → first audible frame).
- **Listening status** — shows listening / reconnecting / off, and a clear error with a
  **Retry** button for denied microphone permission or a missing device.

The LLM is called **only** on a Flashback tap — never on a timer or per utterance. Only
transcript text leaves the browser; no audio is uploaded or stored.

## Audio

Drop royalty-free tracks into `audio/<mood>/`:

```
audio/calm/  audio/tense/  audio/combat/  audio/mystery/
audio/tavern/  audio/horror/  audio/triumph/
```

Supported: `.mp3 .ogg .wav .m4a .flac .opus`. One file per mood is picked at random on each
mood change and crossfaded over ~1.5 s. Moods with no tracks are disabled in the UI.

## Campaign context

`campaign.md` (setting, factions, NPCs, tone) is the built-in **default** campaign. Use the
**Campaign** panel to save your own (name + text, up to 4000 characters, `MAX_CAMPAIGN_CHARS`).
Each is stored as `campaigns/<name>.md`; saving never overwrites an existing campaign. Only the
selected campaign is sent to the LLM, and switching campaigns clears the cached prompt (and
re-warms it) so themes never mix. The ✎ button edits the selected campaign's text (not its title). The selection persists in `campaigns/.selected`.

## Item forge

Scroll below the main page to **The Quartermaster's Forge**. It generates D&D 5e items with the
LLM, only when you press **Forge**. That button is the one LLM call that doesn't come from a Flashback.

- **Source**: **Shop** (wares with prices), **Dungeon** (loot and relics), or **Reward** (a gift
  for a hero). With every selector on "Any", you get a generic item for that source.
- **Region** (any source): use **+** to add one (name and details) and **✎** to edit or delete it.
- **Shopkeep** (Shop): name, notes and an optional home region. Picking a shopkeep also fills in
  their region.
- **Dungeon history** (Dungeon): notes about the place's past.
- **Class** (Reward): the 12 standard classes come with notes already written. You can edit them
  or add your own.
- **How many items**: 1–10.
- **Rarity**: tick the rarities you want, then set each one's relative rate with its slider or number
  box (0–100). The resulting odds per item are shown on the right, and the settings are saved in the
  browser. Each item's rarity is rolled on the server from these rates, and the model is told which
  rarity every item must be.

The prompt includes the selected campaign. Regions, shopkeeps, histories and classes are saved in
`forge.json`. Set `ITEM_LLM_TIMEOUT_S` (default `60`) to bound the call. Failures go to `failures.log`.

## Stats

<http://localhost:8787/stats> shows cue count, median decision and audio latency, percent of
cues where the mood changed, average tokens, and estimated cost per cue. Each cue is appended
to `cues.jsonl` (gitignored):

| Field | Meaning |
| --- | --- |
| `timestamp` | When the cue was logged |
| `window_text` | Transcript text sent to the LLM |
| `mood`, `sfx` | LLM response |
| `mood_changed` | Whether playback switched to a different mood |
| `decision_latency_ms` | Tap → LLM response (every cue) |
| `audio_latency_ms` | Tap → audio start; `null` unless the mood changed |
| `tokens_in`, `tokens_out`, `model` | Usage reported by the provider |
| `est_cost_usd` | Computed from the cost knobs above |

## API

| Route | Purpose |
| --- | --- |
| `GET /` | The app |
| `POST /cue` | `{window_text, window_seconds}` → `{mood, track_url, sfx, latency_ms, tokens_in, tokens_out, model}` |
| `POST /log` | Browser → server cue log entry |
| `GET /stats`, `GET /stats-data` | Stats page and its JSON |
| `GET /moods` | Moods and per-mood track counts |
| `GET /track/{mood}` | Random track URL for a mood (404 if unknown) |
| `GET /moods/{mood}/tracks` | Track filenames in a mood folder |
| `DELETE /moods/{mood}/tracks/{filename}` | Remove a track from a mood (deletes the file) |
| `GET /audio/...` | Static audio files |
| `GET /forge` | Regions, shopkeeps, histories, classes |
| `POST /forge/{kind}`, `PUT/DELETE /forge/{kind}/{id}` | Create, edit or delete one (`kind`: regions, shopkeeps, histories, classes) |
| `POST /generate-items` | `{mode: shop\|dungeon\|reward, count, region_id?, shopkeep_id?, history_id?, class_id?, rarity_weights?}` → `{items, context}` |

## Notes

- `/cue` calls LiteLLM once per Flashback with the last few seconds of narration plus
  `campaign.md` in the system prompt, and parses the model's JSON defensively (code fences
  stripped, mood validated against the mood enum). If the call or parsing fails, the previous
  mood is kept and no sound effects are returned.
  Tokens come from `response.usage`; set `LLM_TIMEOUT_S` (default `20`) to bound the call.
