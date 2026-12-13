# DM Soundscape
Single-page web app. Python FastAPI backend, vanilla JS frontend (no build step).

Flow: browser continuously transcribes the mic into a rolling text buffer (last 15s,
timestamped). When the DM taps FLASHBACK (button or SPACE), the buffer's last N seconds
of text is sent to the backend -> LLM picks mood + scene -> play track + show scene art.

Cost rule: the LLM is called ONLY on a Flashback tap. Never on a timer or per utterance.
No audio is uploaded or stored; only transcript text in memory.

Constraints:
- STT: browser Web Speech API, continuous + interim results. Auto-restart on "end" and
  recoverable errors. Keep behind one function (startListening) so Whisper can be swapped in.
- Rolling buffer: array of {t: ms, text}; prune entries older than 15s. Window length
  is a slider (5-15s, default 12s).
- LLM calls go through LiteLLM (OpenAI-compatible base URL + key from .env; model in .env).
- LLM returns JSON only: {"mood": str, "scene": str, "sfx": [str]}
  mood is one of: calm, tense, combat, mystery, tavern, horror, triumph.
- Tools: play_track(mood), set_scene_art(description), trigger_sfx(name)
- Audio: local files in /audio/<mood>/ (royalty-free). No external audio APIs.
- campaign.md (short summary of setting, factions, NPCs, tone) is loaded into the
  system prompt.
- UI: big Flashback button, live "listening" indicator, live rolling-buffer text
  (what a tap would send), mood indicator, now-playing, scene art panel, cue log,
  manual mood override buttons, volume slider, window-length slider,
  latency readout (ms from tap to sound).
- Log every cue to cues.jsonl: timestamp, window_text, mood, latency_ms, tokens_in,
  tokens_out, model.
- /stats page: cue count, average latency, average tokens and estimated cost per cue.
- README with run steps (Chrome required for Web Speech). No keys committed.
Keep code small. Prefer few files.