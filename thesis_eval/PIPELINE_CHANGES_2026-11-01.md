# Pipeline changes and latency findings — 1 November 2026

Working notes for the thesis. Records what changed in the local speech pipeline on this
date, what was measured, and which conclusions the data does and does not support.

All measurements: Jetson Orin NX 16GB, Llama 3.2 3B Q4_K_M via llama.cpp (CUDA),
whisper.cpp `small.en` (CUDA), Piper TTS, Reachy Mini over WiFi, Brisbane tourism
question bank (`questions_brisbane_verifiable.csv`).

---

## 1. Code changes

Three files, all in `src/reachy_mini_conversation_app/`.

### 1.1 `local_speech/handler.py`

**Blank-audio guard.** whisper.cpp returns the literal string `[BLANK_AUDIO]` (not an
empty string) when a clip contains no speech. The existing `if not transcript` check
did not catch it, so silence reached the LLM as a user turn. The model read it as a
person approaching and replied with an unprompted greeting, which was then spoken and
logged as a real turn.

Consequences before the fix: phantom turns consumed slots in the 10-turn session-reset
cycle, misaligning it with the question bank, and added rows the transcript-similarity
matcher had to discard.

This is worth reporting as a cascaded-pipeline failure mode that a speech-to-speech model
cannot have: no single stage malfunctioned — whisper correctly reported silence — the
fault was in the contract between stages, where one component's sentinel string was
another component's valid input.

**Search context moved from the system message to the user message.** llama.cpp caches
the KV of the longest matching prompt prefix. A system message that changes per question
voids that cache and forces the whole prefix — including tool schemas — to be reprocessed
every turn. The retrieved context now goes in the user turn, leaving the system message
byte-identical across turns.

Ordering inside the user message is: instruction header → search results → `"My question: "`
→ transcript. Context-before-query is standard RAG practice: the question sits closest to
the generation point, and the explicit label stops a small model mistaking the question for
another retrieved snippet.

**`web_search_s` added to the turn log.** Retrieval happens inside the window measured by
`time_to_first_token_s`, so without it a slow network call is indistinguishable from a slow
model. `null` on turns where search did not run.

### 1.2 `config.py`

| setting | value | meaning |
|---|---|---|
| `REACHY_MINI_SEARCH_NO_CACHE` | `True` | search live on every turn, including repeats |
| `REACHY_MINI_TOOL_ALLOWLIST` | `all` | no tool restriction (see §3.2) |

`SEARCH_NO_CACHE` keys cached entries as `<question>#turn<N>` so repeats do not overwrite
each other and the full retrieval trace survives for analysis.

### 1.3 `local_speech/web_search.py`

**Shared HTTP client.** Previously a new `httpx.AsyncClient` was constructed per search,
paying a fresh TCP + TLS handshake every turn. Now one client with keep-alive (300 s).
Measured effect: none detectable — the handshake was not the cost (see §3.3).

**Timing instrumentation.** Logs the HTTP round trip separately from the total time inside
the coroutine, which distinguishes "the API was slow" from "this await was not serviced".

### 1.4 Launch flags (not in the repo — must be set per run)

```bash
# whisper: place-name biasing
--carry-initial-prompt --prompt "Brisbane tourism concierge. Place names: Mount Coot-tha, ..."

# llama: context size
-c 8192
```

`--carry-initial-prompt` matters: without it the prompt conditions only the first chunk,
and each utterance is a separate request.

**These flags are not version-controlled.** A run that accidentally uses `-c 4096` shows a
~2.4 s TTFT shift that would be easy to misread as a model effect.

---

## 2. Measurement method

Per-turn JSONL log written by the handler. Latency is decomposed as:

```
time_to_first_token_s  =  web_search_s  +  model prefill
time_to_first_audio_s  =  time_to_first_token_s + sentence completion + Piper synthesis
```

Turn 1 of each session is a warm-up (excluded by design; `search: off`). Statistics below
use live-search turns only.

---

## 3. Findings

### 3.1 Context size dominates — the largest single effect measured

| config | n | TTFT mean | median | range |
|---|---|---|---|---|
| `-c 4096` | 9 | **7.00** | 6.70 | 6.34 – 8.23 |
| `-c 8192` | 9 | **4.62** | 4.79 | 2.90 – 7.08 |

−2.4 s on the mean. The distributions barely overlap: the fastest turn at 4096 (6.34 s) is
slower than the median at 8192.

Mechanism: at 4096, prompt + retrieved context + generation did not fit, so llama.cpp
context-shifted and reprocessed the prefix every turn, defeating the cache. At 8192
everything fits and the prefix is served from cache.

**Implication: prompt length within the context window is nearly free; exceeding the window
is expensive.** Token-count reasoning about prompt cost is the wrong model.

### 3.2 Tool schema size had no measurable effect

The full tool set is 13,211 chars (~3,670 tokens), 90% of it `play_emotion` (9,183) and
`dance` (2,691), which enumerate every move by name. A restricted set of 4 tools is 3,412
chars (~948 tokens).

A/B at `-c 8192`, same questions in the same order:

| config | n | TTFT mean | median | range |
|---|---|---|---|---|
| 4 tools (~948 tok) | 9 | 4.62 | 4.79 | 2.90 – 7.08 |
| all 7 (~3,670 tok) | 15 | 4.87 | 5.32 | 3.02 – 7.15 |

Paired comparison on 8 matched turns: mean delta **+0.40 s**, SD of deltas ≈ 2.1 s, so
SE ≈ ±0.74 s. Five turns slower with all tools, three faster, deltas ranging −2.35 to
+3.07 s. **Indistinguishable from zero.**

Decision: tool restriction removed (`TOOL_ALLOWLIST=all`). The mechanism in §3.1 explains
why — cached prefix tokens cost almost nothing.

Note this is a *negative* result and should be reported as one. An earlier intuition that
~3,600 tokens of unused tool schema must cost latency was not borne out.

Tool-call usage across all 808 logged turns to date: 16 calls total — `head_tracking` 12,
`play_emotion` 2, `do_nothing` 2, `dance` 0. So the schemas are nearly never exercised, but
they are also nearly free.

### 3.3 Retrieval is the only source of TTFT variance

Decomposed over the two full 100-turn runs (`-c 8192`, all tools, live search every turn):

| component | 3B mean | 3B median | 3B range | 8B mean | 8B median | 8B range |
|---|---|---|---|---|---|---|
| `web_search_s` | 2.11 | **2.77** | 0.42 – 4.48 | 2.43 | **2.81** | 0.45 – 5.89 |
| model prefill | 2.95 | **2.73** | 2.41 – 4.09 | 4.17 | **3.70** | 3.13 – 6.47 |
| TTFT | 5.06 | 5.56 | 2.88 – 8.00 | 6.61 | 6.71 | 3.76 – 10.04 |

Model prefill is tightly bounded — the 3B spans 2.41–4.09 s across 100 turns, a 1.7 s spread,
most of which is the handful of longest search contexts. Retrieval spans 0.42–5.89 s, an order
of magnitude. TTFT tracks `web_search_s`, not dialog depth or reply length, neither of which
showed any correlation.

An earlier 8-turn sample of the same configuration put search median at 0.88 s. That figure
should not be used: with n=8 the sample missed the slow tail entirely. The 100-turn median is
2.77 s, roughly 3x higher. Anything quoting the small sample understates the retrieval cost
substantially.

**The variance is external.** Instrumented timing on a slow turn:

```
Tavily timing: http 3.06s | total in-coroutine 3.06s
```

No gap between the HTTP round trip and the total — so the cost is the API call itself, not
event-loop starvation or scheduling. A standalone benchmark of the same query repeated three
times returned 0.33 s consistently, but that is almost certainly Tavily's own result cache;
distinct queries vary 0.44 – 3.06 s.

**This is not engineerable away on-device.** It is a genuine deployment constraint and
arguably more interesting than the local pipeline numbers, because it is the one cost the
system cannot control.

### 3.4 ASR on proper nouns

"Mount Coot-tha" transcribed as:

- before the whisper prompt: `Mount Kuthaw`, `Mount Ko Coop`
- after `--prompt` with a place-name list: `Mount Koet-tha`

Improved but still wrong. `stt_transcribe_s` was unchanged (~1.38 s before, ~1.41 s after),
so the prompt costs nothing measurable.

The prompt biases decoding, it does not constrain it. Remaining mitigation, not yet
implemented: fuzzy-match the transcript against a gazetteer before it becomes the search
query. This matters because under speech-driven RAG the misheard name *is* the query, so one
ASR error corrupts retrieval and the answer. The two mitigations — decoder biasing and
post-hoc correction — are worth reporting separately: one lowers the error rate, the other
contains the blast radius.

---

## 4. Comparability warning

These runs are **not** comparable with the six earlier conditions.

| condition | retrieval regime | TTFT |
|---|---|---|
| 3B, no search (original) | — | 2.33 |
| 3B + search (original) | cached: 10 live calls / 100 turns | 3.37 |
| 3B + search (1 Nov) | live every turn: 100 calls / 100 turns | 4.06 – 4.87 |

The original conditions served 90% of turns from cache at ~0 s, giving an amortised search
cost of roughly 0.3 s per turn. Live-per-turn retrieval pays ~1.2 s per turn on average.
The +1.3 to +1.8 s gap is explained entirely by the regime change, not by a regression.

Subtracting measured search cost, model prefill is ~2.7 s now versus 2.33 s for the original
no-search condition — i.e. the model side did not regress.

**Treat live-per-turn as a separate experimental condition.** Caching isolates the model as
the only variable across repeats, which is better for controlled comparison; live retrieval
is more representative of deployment, where each guest gets a fresh lookup and result drift
is part of the behaviour. Both are defensible; they are not the same measurement.

---

## 5. Known open items

- **Head does not stay raised.** `wake_up` executes (daemon reports the trajectory running,
  motors enabled, control loop 49.6 Hz, `nb_error: 0`), but `MovementManager` commands its
  idle pose at 100 Hz and overrides it within milliseconds. The idle pose is
  `create_head_pose(0,0,0,0,0,0)` — a bare identity matrix — at `moves.py:558`. Not fixed.
- **Daemon status field is misleading.** `backend_status.ready` and `last_alive` are set once
  in `RobotBackend.__init__` and never updated, so the API always reports `ready: false` /
  `last_alive: null` regardless of actual state. Only `control_loop_stats`, `error` and
  `motor_control_mode` are refreshed. Do not use `ready` as a health signal — use `nb_error`
  and the loop frequency.
- **Gazetteer post-correction** for place names (see §3.4) — not implemented.
- **Perceived-latency mitigation** — the robot is silent for the whole retrieval window. A
  short spoken acknowledgement at STT completion would cover 0.4–3.1 s of dead air. Does not
  reduce TTFT; changes what the guest experiences, which is the metric that matters for a
  concierge.
- **Prompt confound (carried over).** Llama 3B and 8B no-search conditions ran under the
  earlier system prompt that discouraged answering; later runs used the revised one.

---

## 6. Reproducing this configuration

```bash
# Terminal 1 — whisper (CUDA)
/home/aksh/whisper.cpp-cuda/build/bin/whisper-server \
  -m /home/aksh/whisper.cpp-cuda/models/ggml-small.en.bin \
  --host 127.0.0.1 --port 8081 \
  --carry-initial-prompt \
  --prompt "Brisbane tourism concierge. Place names: Mount Coot-tha, South Bank Parklands, Lone Pine Koala Sanctuary, Surfers Paradise, Gold Coast, Queensland Museum, Kurilpa Bridge, Australia Zoo, Beerwah, Brisbane CBD, Roma Street, Fortitude Valley, Woolloongabba, Indooroopilly, Toowong, Kangaroo Point, Story Bridge, Queen Street Mall, Brisbane Airport."

# Terminal 2 — llama (CUDA)
/home/aksh/llama.cpp-cuda/build/bin/llama-server \
  -m /home/aksh/models/llama-3b-q4km.gguf \
  --host 127.0.0.1 --port 8080 -ngl 99 -c 8192

# Terminal 3 — the app
cd /home/aksh/Reachy_Mini_LLM && source .venv/bin/activate
source scripts/robot_audio_env.sh
export REACHY_MINI_TURN_LOG=~/turnlogs/live_$(date +%Y%m%dT%H%M%S).jsonl
reachy-mini-conversation-app --local-speech --debug --robot-host <robot-ip>
```

Robot IP changes with the network; resolve via mDNS (`getent hosts reachy-mini.local`) — the
daemon advertises `_reachy-mini._tcp` with its address.

`REACHY_MINI_TURN_LOG` has no `.env` default and must be exported per run, or sessions append
to one file (this previously produced a 149-turn log spanning three sessions).

---

## 7. Data

| run | config | n live | TTFT mean |
|---|---|---|---|
| `live_20261101T192118` | `-c 4096`, 4 tools | 9 | 7.00 |
| `live_20261101T193417` | `-c 8192`, 4 tools | 9 | 4.62 |
| `live_20261101T195037` | `-c 8192`, all 7 | 15 | 4.87 |
| `live_20261101T202038` | 3B, `-c 8192`, all 7, `web_search_s` logged | 100 | 5.06 |
| `live_20261102T150334` | 8B, `-c 8192`, all 7, live search every turn | 100 | 6.61 |

Logs in `~/turnlogs/`. Earlier condition summaries in `~/*_summary.csv`.

The configuration-comparison runs are small (n = 9–16): effects in §3.1 are large relative
to the spread and well supported, but the null result in §3.2 is adequately powered only to
exclude effects larger than roughly ±1.5 s. The two graded condition runs are n = 100 and
carry the latency and accuracy figures in §3.3 and §8.

Scored outputs:

| condition | graded CSV |
|---|---|
| 3B, live search | `results/live_live_3b_searchlive_c8192_20261102T011234Z*` |
| 8B, live search | `results/live_live_8b_searchlive_c8192_20261102T081820Z_graded*` |


---

## 8. Model size: 3B vs 8B under live retrieval

Both runs used identical configuration — `-c 8192`, all 7 tools, live search on every turn,
same 10-question bank, 10 repeats — and differed only in the GGUF loaded. Search latency was
statistically indistinguishable between them (median 2.77 vs 2.81 s), which confirms the two
runs saw comparable network conditions and isolates the model as the only varying factor.

| metric | 3B | 8B |
|---|---|---|
| judge score (1–10) | 6.11 | 6.16 |
| correct | 31% | 29% |
| partial | 47% | **58%** |
| incorrect | 22% | **13%** |
| WER raw / normalised | 0.047 / 0.010 | 0.058 / 0.023 |
| model prefill (median) | 2.73 | 3.70 |
| TTFT (median) | 5.56 | 6.71 |
| time to first audio | 7.24 | 10.34 |

**The mean score is flat; the error mode changed.** 6.16 vs 6.11 is noise. But incorrect
answers fell from 22% to 13%, and the difference went almost entirely into *partial* rather
than *correct*. The larger model is not more often right — it is less often confidently
wrong. With retrieved context in the prompt it hedges toward incomplete answers instead of
asserting something false. For a concierge deployment that is the preferable failure mode,
and it is invisible in the mean.

**Cost:** +0.97 s model prefill and +3.10 s to first audio. The first-audio penalty exceeds
the prefill penalty by ~2 s, which is *not* model size — it is the 8B generating longer
replies before the first sentence completes and TTS can begin. That portion is steerable
through prompt instructions on reply length and should be reported as a decode/verbosity
effect, not a capacity cost.

**By difficulty** (8B): easy 7.63, medium 5.47, hard 5.56. Medium scores as poorly as hard,
and `m1`/`m3` both returned 0% correct with 90% partial — a structural failure on those two
items rather than a capacity limit, most likely the forced-enumeration judge penalising
answers that omit one entity of several. `h1` (40% incorrect) and `h3` (44% incorrect) carry
nearly all remaining errors.

**Confounds.** WER was higher in the 8B run (0.058 vs 0.047 raw), which is an ASR property
and model-independent, so the two runs were not acoustically identical and a small part of
the score difference is confounded with room conditions. `h3` recorded 9 repeats, not 10 —
one playback did not register, giving 99 graded rows.

**Conclusion.** No accuracy gain for ~+1 s prefill and +3.1 s to first audio. Where perceived
latency matters more than the error-mode shift, the 3B is the better operating point.
