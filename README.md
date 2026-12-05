![ci](https://github.com/Saravanakishore04/speed-coach/actions/workflows/ci.yml/badge.svg)

# 🏃 Speed Coach: a voice running coach

Speed Coach talks to you through your headphones while you run. It reads out your distance and pace as you go, and you can ask it questions out loud without looking at your phone:

> *"What's my pace?"* · *"Should I slow down?"* · *"What do I need to run to finish 5k in 30 minutes?"* · *"How does this compare to my last run?"*

Each answer goes through a voice pipeline: **speech-to-text → LangGraph tool-calling agent → text-to-speech**. You start a question with the Enter key (push-to-talk) or, optionally, by saying a wake phrase (`--wake`). Every number the agent says comes from a tool that reads the live run data or your past runs. An evaluation harness checks that the answers are correct, that every number in them traces back to real data, and how quickly they arrive.

> **Scope:** this version covers the AI coaching part. GPS isn't built yet: a seeded simulator generates realistic run data (pace profile plus a heart-rate model), and a CSV replay source is the place where a real phone GPS or Bluetooth heart-rate feed will plug in later. All results below come from simulated runs.

---

## Architecture

```mermaid
flowchart LR
    subgraph Telemetry
      SRC[Simulator / CSV replay<br/>later: phone GPS + BLE HR] --> SES[RunSession<br/>rolling pace · splits · zone time]
    end
    SES --> SAFE[SafetyMonitor<br/>rule-based HR alerts]
    SES --> ANN[Announcer<br/>every km / N min]
    MIC[Mic<br/>push-to-talk or wake word] --> STT[STT<br/>faster-whisper / OpenAI]
    STT --> RT{Router<br/>exactly one clear tool?}
    RT -- yes --> FAST[Fast path<br/>tool + template, no LLM]
    RT -- no --> AG
    subgraph AG[LangGraph agent]
      direction TB
      LLM[LLM node] -- tool_calls --> TOOLS[Tool node]
      TOOLS -- ToolMessages --> LLM
    end
    FAST --> SES
    TOOLS --> SES
    TOOLS --> HIST[(ChromaDB<br/>past runs)]
    SAFE -- priority 0 --> Q[SpeechQueue]
    AG -- priority 1 --> Q
    FAST -- priority 1 --> Q
    ANN -- priority 2 --> Q
    Q --> TTS[TTS<br/>Windows voice / pyttsx3 / OpenAI] --> HP[🎧]
```

Design choices worth knowing:

| Decision | Why |
|---|---|
| **Safety alerts are rules, not LLM** | They run on every sample, so a slow or failed model call can never delay a heart-rate warning. They jump the speech queue. |
| **Routine announcements are templates** | Zero latency and no chance of a made-up number in the updates you hear most often. |
| **Tools return raw numbers *and* formatted strings** | The LLM can quote `"5:42 /km"` word for word instead of doing arithmetic, and grounding can be checked automatically. |
| **A keyword router with a fast path** | When a question clearly needs exactly one tool, the tool runs and a template composes the answer with no LLM call. Everything else goes to the agent, which sees all seven tools. |
| **RAG retrieves runs; Python does the maths** | ChromaDB finds the relevant past runs (semantic search plus filters on run type and date, re-ranked by how recent they are). Time differences at the same distance are computed from stored splits, not by the LLM. |
| **The LLM is swappable** | OpenAI, Anthropic or Ollama (local), or `offline`: a rule-based model that works with no API key, used for tests, CI and as the evaluation baseline. |
| **Graceful failure** | If a tool errors, the error goes back to the model. If the model times out or returns nothing, the runner still hears an answer read straight from the telemetry. Tool rounds are capped. |
| **Recorders and speech backends are interchangeable** | The recorder, STT and TTS sit behind small interfaces, so push-to-talk and wake word share one pipeline, and tests inject fakes. |

---

## Quick start

```bash
git clone <this repo> && cd speed-coach
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"                 # core: langgraph, chromadb, no API keys needed

# 1) Ask questions against a simulated run (offline model, no keys)
speed-coach ask "what's my pace?" "should I slow down?" "how does this compare to my last run?" \
    --profile zone_drift --at-min 14

# 2) Live session in text mode (simulator at 10x speed; type questions)
speed-coach run --profile easy --speed 10

# 3) Run the evaluation harness
speed-coach eval
```

On Windows, if the `speed-coach` command isn't found, use `python -m speed_coach.cli ...` and `python -m pytest`.

### Settings file (`.env`)

Copy `.env.example` to `.env` in the project folder. Whatever you set there (provider, model, API keys) is loaded on every run, so you don't have to set it again in each new terminal:

```
SPEED_COACH_PROVIDER=ollama
SPEED_COACH_MODEL=llama3.2:3b
```

### Free local LLM with Ollama

Install [Ollama](https://ollama.com), then `ollama pull llama3.2:3b` (2 GB, fits an 8 GB laptop; use `qwen2.5:7b` if you have 16 GB). If Ollama isn't running or the model isn't downloaded, Speed Coach stops straight away with a message saying what to do.

---

## Voice mode

```bash
pip install -e ".[ollama,voice]"        # or [openai,voice] / [anthropic,voice]
cp .env.example .env                    # add OPENAI_API_KEY only if you use OpenAI
# Linux needs: sudo apt install libportaudio2 espeak-ng

speed-coach run --mode voice --provider ollama --model llama3.2:3b --profile easy --speed 1 \
    --target-zone 2 --target-km 5 --target-min 32
# Press Enter, ask, press Enter. Answers are spoken through your default audio output.
```

- **STT:** `faster-whisper` by default (local `base.en`, int8 on CPU, with a running-vocabulary prompt so "zone two" and "splits" are heard correctly). `--stt openai` uses OpenAI's API.
- **TTS:** on Windows the default is the built-in Windows voice. It is synthesized to a WAV in a separate PowerShell process and played with `sounddevice` after a short silent lead-in (this avoids `pyttsx3` going silent after the first sentence in a background thread, and stops Bluetooth earbuds clipping the first syllable). Elsewhere the default is `pyttsx3`. `--tts openai` gives a nicer voice but needs the network.
- **Headphone button as push-to-talk:** most Bluetooth headphones send a media key. Map it to Enter (for example with your OS's keyboard shortcuts or `xbindkeys` / AutoHotkey) and the headphone button starts and stops recording.

### Hands-free with a wake word (optional)

```bash
pip install -e ".[ollama,voice,wake]"
python -c "import openwakeword; openwakeword.utils.download_models()"   # one-time model download

speed-coach run --mode voice --wake --provider ollama --model llama3.2:3b --profile easy --speed 1
```

Say **"Hey Jarvis"**, pause for about half a second, then ask your question. The recording ends after about one second of quiet.

- The built-in phrases are `hey_jarvis` (default), `alexa`, `hey_mycroft` and `hey_marvin` (`--wake-phrase`). A custom phrase such as "Hey Coach" needs a model trained with openWakeWord.
- The detector is muted while the coach is speaking, so it doesn't trigger itself. Headphones are recommended; without them the microphone also picks up the speaker.
- The wake word is detected a moment after you finish saying it, so asking immediately can clip the first words.
- Push-to-talk stays the default and the fallback: wind, breathing and footsteps make a wake word less reliable outdoors.

---

## Commands

| Command | What it does |
|---|---|
| `speed-coach run` | Live session. `--mode text\|voice`, `--wake`, `--wake-phrase`, `--profile`, `--speed`, `--replay file.csv`, `--provider`, `--stt`, `--tts windows\|pyttsx3\|openai\|print`, `--announce-km`, `--announce-min`, goal flags. Saves the run to history when it finishes and logs each question with its latencies to `~/.speed_coach/logs/`. |
| `speed-coach ask "..."` | Questions against a simulated state at `--at-min`. Add `--speak` to hear the answer. |
| `speed-coach history list\|trend\|search\|seed\|clear` | Look at or manage the ChromaDB run store (`~/.speed_coach/history`). |
| `speed-coach eval` | Evaluation harness (see below). `--variant optimized\|baseline`. |
| `speed-coach compare` | Runs the eval twice on the same model (baseline, then optimized) and writes a side-by-side table. |

Shared flags: `--max-hr`, `--resting-hr`, `--age`, `--zone-method percent_max|karvonen`, `--run-type`, `--target-zone`, `--target-km`, `--target-min`.

Simulator profiles: `easy`, `tempo`, `intervals`, `fade`, `hr_spike`, `zone_drift`, `dropout`.

---

## The agent

A `StateGraph(MessagesState)` with an `agent` node (the LLM with tools bound) and a `tools` node, looping until the model answers (at most three tool rounds, then one final call without tools). Every call records a trace: which tools ran, what they returned, LLM time and tool time. It keeps the last two turns, so follow-ups like *"and my pace?"* work.

| Tool | Grounded in |
|---|---|
| `get_current_stats` | elapsed time, distance, rolling 30 s pace, average pace, heart rate, zone, last split, goal |
| `get_splits` | per-km splits, fastest and slowest km, slowing down or speeding up |
| `get_heart_rate_zones` | zone ranges in bpm, time in each zone, target-zone status, advice to hold / ease off / push |
| `pace_for_goal` | required pace for the distance left, projected finish time, on track or not |
| `compare_with_past_runs` | **RAG**: vector search over run summaries in ChromaDB, plus time difference at the same distance and heart-rate difference |
| `get_progress_trend` | pace and heart-rate trend over recent runs, fastest and longest run |
| `get_recent_alerts` | safety alerts raised during this run |

**Run history (RAG).** Each finished run is stored as a short written summary (date, type, distance, pace, heart rate, main zone, notes such as "windy on the far side of the lake") with its numbers in the metadata. Phrases like *"last week"*, *"my last run"* or *"yesterday"* become date filters. Embeddings come from `sentence-transformers/all-MiniLM-L6-v2` if it's installed (`pip install -e ".[embeddings]"`), otherwise from a built-in feature-hashing embedder that works offline. `data/sample_runs.json` holds 16 **synthetic** sample runs over eight weeks with a gentle improvement trend (made by `scripts/make_sample_runs.py`), so comparisons work on day one. Real runs are added as you finish them.

**Heart-rate safety rules** (`speed_coach/safety.py`; each has a hold time and a cooldown so it doesn't repeat):

| Rule | Trigger | Level |
|---|---|---|
| `critical_hr` | heart rate at or above 95% of max for 15 s | critical: "slow down to a walk now" |
| `hr_spike` | rise of 30 bpm or more within 10 s | warning: possible sensor glitch, check how you feel |
| `zone5_sustained` | zone 5 for over 60 s on a run that isn't intervals | warning |
| `above_target_zone` | above the target zone's ceiling + 3 bpm for 45 s | coaching nudge |
| `hr_dropout` | no heart-rate reading for 20 s | info |

---

## Evaluation harness

`speed-coach eval [--provider openai] [--audio] [--judge openai]`

There are 26 scenarios in `eval/scenarios.yaml`, in these categories: live stats, splits, HR zones, goal pacing, history/RAG, safety, rephrased questions and out-of-scope questions. Each scenario rebuilds a fixed run state (simulator profile stopped at minute N, seeded history) and asks one question, sometimes after earlier turns.

| Metric | How it's computed |
|---|---|
| **Answer accuracy** | The expected facts come from `eval/facts.py`. Derived values such as the required pace are recomputed there from the formula; live values (distance, pace, heart rate) are read from the same run snapshot the tools read. The telemetry maths itself is covered by `tests/test_telemetry.py`, so the eval measures the LLM and tool layer and the unit tests measure the calculations. A scenario passes if the answer states each fact within tolerance, the right tool was called, the required keywords are there and it stays under a word limit (40–50 words) so it can be heard mid-run. Reported as pass rate and mean check score. |
| **Numeric grounding** | Every number in the answer (paces, times, distances, bpm, dates) must match a value in that turn's tool outputs or in the question, allowing for the rounding implied by how it's written: "2.5 km" matches 2.54, "6:05" matches 365 s ± 1. Anything else counts as a made-up number. Grounding checks that a number exists in the tool output; accuracy checks that it is the right number for the question. Reported as mean grounding and the share of answers with no made-up numbers. |
| **Voice response latency** | Agent time (LLM + tools) for every scenario, with p50 / p95 / max, split by route (fast path or LLM). With `--audio`, each question is spoken by TTS and transcribed by STT, so the agent gets the **transcribed** text, as in a real run. The report then adds STT time, TTS time, total latency, and the word error rate of the transcript. |
| LLM judge (optional) | `--judge openai` adds a 1–5 rubric score. |

Reports are written to `eval/reports/*.json` and `*.md`. Use `--fail-under 0.85` to make CI fail on a regression.

### Baseline vs optimized agent

Testing with a small local model (llama3.2:3b on a CPU-only, 8 GB laptop) showed two problems: about 25 s per answer, and the model sometimes quoted the wrong field (for example the average pace instead of the required pace). The `optimized` variant (default) makes three changes; `--variant baseline` keeps the original behaviour so the two can be compared:

1. **A `summary` field first in every tool result**: a ready-made sentence such as "Need 6:03 /km for the remaining 2.65 km to finish 5 km in 30:00". Small models copy it instead of picking a field out of 15.
2. **Hybrid routing (fast path)**: when the keyword router finds exactly one tool for the question ("what's my pace?"), that tool runs and a template composes the answer with no LLM call. Ambiguous, multi-part or unrecognised questions go to the LangGraph agent.
3. **Shorter prompt**: one-line tool descriptions and a compact system prompt, so each LLM call processes fewer tokens.

The eval warms the model up once before the first question, so model loading time ("cold start") is reported separately and not mixed into per-question latency.

**Result** (Ollama, llama3.2:3b, 8 GB CPU laptop, 26 scenarios, one run at temperature 0.2; [full report](eval/reports/compare-ollama-20261130-134557.md)). Reproduce with `speed-coach compare --provider ollama --model llama3.2:3b`:

| Metric | Baseline | Optimized |
|---|---|---|
| Answer accuracy (pass rate) | 69% (18/26) | 96% (25/26) |
| Answer accuracy (mean check score) | 83% | 98% |
| Numeric grounding | 99% | 100% |
| Answers with zero ungrounded numbers | 96% | 100% |
| Agent latency p50 | 26.25 s | 0.00 s |
| Agent latency p95 | 35.22 s | 18.10 s |
| LLM calls per question (mean) | 1.88 | 0.31 |
| Answered without an LLM call | 0% | 85% |

How to read it:

- Most of the gain comes from routing around the small model: 85% of the scenarios take the fast path. Questions that still reach the LLM (rephrased or out-of-scope ones) take 15 to 33 s.
- The three changes were measured together. The code has separate switches for the summary field, the compact prompt and the fast path, so each can be tested on its own.
- The router and the scenarios were written by the same person, there are only three rephrased-question scenarios, and this is a single run, so treat the percentages as indicative, not as a benchmark.
- One scenario still fails: an out-of-scope question about music is answered with pace numbers (grounded, but not relevant).

**Offline baseline** (`--provider offline`, the rule-based model; [full report](eval/reports/baseline-offline.md)):

| Metric | Offline baseline |
|---|---|
| Answer accuracy (pass rate) | 92% (fails 2 of 3 rephrased questions: keyword routing is brittle) |
| Numeric grounding | 100% (it only fills templates from tool output) |
| Agent latency p95 | ~8 ms |

The offline model proves the plumbing (tool protocol, tracing, fallback), not real language-model behaviour.

### Measured on a real microphone

First live voice sessions (Windows laptop, CPU only, Bluetooth earbuds, simulated run, `llama3.2:3b`). A handful of utterances on one machine, so these are indications, not benchmarks:

| Measure | Result |
|---|---|
| Speech-to-text (`base.en`, int8, CPU) | about 0.75 to 2.0 s per question (6 utterances; the first includes warm-up) |
| Wake word ("Hey Jarvis") | peak scores 0.38 to 0.97 over four attempts; no false triggers in a quiet room |
| Question answered through the LLM, end of speech to first spoken word | about 22 s (one session) |
| Question answered on the fast path | no LLM wait; the time is STT plus speech start |

The per-question numbers are written to `~/.speed_coach/logs/*.jsonl`. `speed-coach eval --audio` runs the same measurement over the 26 scenarios with synthetic speech.

---

## Known limitations

- **Simulated data only.** GPS and a heart-rate strap aren't connected; the heart-rate safety rules are tested on simulated runs only and are not medical advice.
- **Push-to-talk is the default.** The wake word is optional, uses a built-in phrase, and ends recording on a simple loudness check, not a voice-activity model. It has not been tested outdoors.
- **Multi-part questions.** The fast path fires only when the router finds exactly one tool, so a question with two intents ("should I slow down and what's my pace?") can get a partial answer. Routing multi-intent questions to the LLM is the fix.
- **Small-model latency.** Anything that reaches llama3.2:3b on CPU takes 15 to 30 s; a larger model or a GPU is needed for a snappier LLM route.
- **Alerts don't interrupt speech** that is already playing, and a recording is capped at 15 s.
- **Eval scope.** Grounding and accuracy are measured on the LLM and tool layer; speech-to-text accuracy (word error rate) on real outdoor audio has not been measured.

---

## Project layout

```
speed_coach/
  telemetry.py     RunSession / RunSnapshot / splits / zone time
  simulator.py     seeded run simulator, real-time feed, CSV replay
  hr_zones.py      5-zone model (% of max HR or Karvonen)
  safety.py        rule-based HR safety monitor
  announcer.py     interval announcements
  history.py       RunSummary, ChromaDB store, embedders, comparisons, trend
  tools.py         LangChain tools grounded in telemetry + history
  llm.py           provider factory, keyword router, OfflineCoachModel
  agent.py         LangGraph graph, fast path, tracing, fallback
  coach.py         orchestrator (threads, speech priorities, turn logs)
  voice/           recorders (push-to-talk, wake word), STT, TTS, SpeechQueue
  eval/            number extraction + grounding, ground-truth facts, harness
eval/scenarios.yaml
data/sample_runs.json   synthetic history       data/sample_run.csv   replay example
tests/                  40 pytest tests (no network or API keys)
```

## Roadmap

- **GPS**: a small phone app (or Strava/GPX import) that streams `t, distance, hr` to `RunSession`; a BLE heart-rate strap
- Wake word: a custom "Hey Coach" model and a proper voice-activity detector for end of speech
- Streaming TTS (start speaking on the first sentence) and interrupting the coach mid-answer
- Send multi-intent questions to the LLM instead of the fast path
- Runtime grounding guard: regenerate any answer that contains a made-up number

> ⚠️ Not a medical device. Heart-rate thresholds are cautious coaching rules of thumb.
