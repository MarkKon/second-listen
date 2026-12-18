# Dictation engine

Local speech-to-text engine for the menu bar dictation app. Cohere Transcribe 2 Nano
(`CohereLabs/cohere-transcribe-2.0-nano`, 8-bit MLX) does pseudo-streaming. The 2B model
(`CohereLabs/cohere-transcribe-2.0`, 4-bit MLX) gives a second opinion on each settled phrase.
Both models run directly in pure MLX (`mlx_asr.py`, no PyTorch/MPS runtime loaded) with
exact prefix-verified decoding and bounded Metal cache memory.

```
uv run engine/server.py [--port 8767] [--host 127.0.0.1] [--no-check] [--nano-bits 8] [--check-bits 4] [--cache-limit-mb 128] [--no-join] [--context-s 20] [--no-revise]
uv run engine/test_engine.py ~/data/second-listen/test/1356.wav --port 8767
uv run --extra experiments engine/replay.py --port 8767 --fast [--json out.json] [session ...]
```

`replay.py` streams each saved session's `audio.wav` through a running engine and scores the settled text
against the user's corrected `text`: WER with transformers' `EnglishTextNormalizer` + jiwer, per session and
pooled, um/uh counts, time from stop to done, and Nano pass times. It saves nothing. With `--fast` it feeds the
next 250 ms chunk as soon as the engine has run voice detection over the previous one, so phrases are cut
exactly as in real time, in about a quarter of the time.

| flag | effect |
|---|---|
| `--port` | port, default 8766 (the app's port; use 8767 for a second, development engine) |
| `--no-check` | no 2B second opinion. Saves about 1.2 GB of GPU memory; `check` stays `null` |
| `--nano-bits` | Nano weight quantization (`4`, `6`, `8`, `16`; default `8` = 475 MB, 0% WER loss) |
| `--check-bits` | 2B check model quantization (`4`, `6`, `8`, `16`; default `4` = 1.19 GB) |
| `--cache-limit-mb` | MLX Metal scratch-buffer cache cap in MB (default `128`; cleared to `0` when idle) |
| `--redecode-ms` | minimum new audio for each live pass, 50–1000 ms, default 150 |
| `--sessions-folder` | override the output directory for saved takes |
| `--no-join` | (when a context pass is unavailable) keep the sentence break ("my. Voice") that Nano puts at every phrase cut |
| `--context-s` | seconds of earlier speech a settling phrase is decoded after, default 20; `0` decodes each phrase alone |
| `--no-revise` | let the context pass fix only the previous phrase's final punctuation, not its words |

The server answers right away. The models load in a background thread, and nothing touches the
network (`HF_HUB_OFFLINE=1`). Nano is ready in ~1.1 s and the 2B model ~1.2 s later. Audio sent
before Nano is ready is buffered and transcribed once it is.

A browser fallback UI is served at `/`. Dotted underline means the 2B model disagrees; a highlight
means Nano is unsure.

## Live configuration

`GET /api/config` and the `config` field of `GET /api/health` report the current settings.
Native clients can post a JSON object to `/api/config` with any subset of these keys.
The response is the full configuration. The app persists it for automatic engine launches.

```json
{"nano_bits":8,"check":true,"check_bits":4,"context_s":20,"revise":true,"join":true,"redecode_ms":150,"cache_limit_mb":128}
```

An optional `version` selects a complete local Nano checkpoint under
`$SECOND_LISTEN_DATA/models/<version>` (default root `~/data/second-listen`).
Use `base` for the original weights. The CLI accepts `--version NAME`.
Switching follows the same idle requirement as changing Nano precision.
A failed live switch preserves the active weights. A failed startup selection
falls back to the original. Saved sessions record the selected version at start.

Allowed precisions are 4, 6, 8 and 16 (BF16). Context ranges from 0 to 34 seconds and
the cache limit from 0 to 4096 MiB. Invalid requests return HTTP 400. A Nano precision
change during dictation returns 409. Retry after the session settles. New weights warm
before publication, so allow temporary space for both copies. Queued second opinions
can finish with the old model. Completed transcripts and edits stay available.

Run `make integration` from the root with cached models and [a test WAV](../README.md#development).
It starts its own temporary server, exercises all precisions and saves only to a temporary directory.

## How it works

- **Phrases.** An energy VAD cuts the stream at pauses of at least 0.8 s, and forces a cut at the
  quietest 100 ms once a phrase reaches 20 s. The open phrase is re-transcribed every 0.15 s of new
  audio (`final: false`). When it settles it is transcribed once more (`final: true`).
- **Uncertainty.** `unc[i]` is the maximum token entropy (bits) over the letter and digit tokens of
  word *i* of `model_text.split()`. It is `null` when words and tokens can't be matched, and after a
  user edit.
- **Settled text uses context.** Nano decodes short phrases badly on their own ("for what have they doing").
  So when a phrase settles, Nano decodes it after up to 20 s of the session's earlier speech, within its
  35 s window. The context is speech only:
  - every earlier phrase is trimmed to its voiced span (0.3 s before, 0.25 s after);
  - the spans are joined with 0.3 s of silence, so pauses and editing gaps are skipped;
  - merged segments contribute the spans of their original phrases.

  The new phrase's words are split off by the word timestamps Nano produces in the same pass
  (`return_alignment_logits` + `align_word_timestamps`). A word belongs to the new phrase if its midpoint
  lies after the middle of the silence inserted before it.

  Timestamps were chosen over aligning the context transcript with the previous settled text. The
  context pass is there to change words, often right at the cut ("I still can't" vs "I still get"), and
  short phrases repeat words ("so", "I did"), so a text alignment is ambiguous exactly where it matters.
  The cut, on the other hand, lies in silence at a known time. This also means the split doesn't depend
  on the user's text, so edited and merged context phrases need no special case.

  If the words can't all be timed, or they come out of order, the phrase is decoded alone. The same
  happens if nothing lands after the cut although the phrase has more than 0.5 s of voice.

  **Fillers.** The context pass sometimes drops a filler ("uh") at a cut, so fillers that the
  phrase decoded alone has are put back. The standalone text is the last live pass, so this costs
  nothing.
- **Revising the previous phrase (`rev`).** The same pass hears the previous phrase with speech on both
  sides, so its words replace that phrase's text. This applies only if the previous phrase is not
  user-owned and lies entirely in the context; fillers are kept as above. With `--no-revise`, only its
  final punctuation is taken over.

  This is why **the settled text of the previous segment can change once more when the next phrase
  settles; its `rev` counter increases**. It is still final within ~0.4 s of stop.

  No whole-session pass is made after stop. On the replayed sessions the context decode already
  matches it (pooled 3.0% vs Nano on each session's whole speech at 3.3%), and a 2-minute session would
  take over 1 s, beyond the 0.5 s budget.
- **User-owned segments.** A segment the user edited or merged (`edited: true`) is never changed by the
  engine again: no revision, no punctuation fix. Its audio still serves as context.
- **Phrase boundary (join, `--context-s 0` only).** When a phrase settles and the pause before it was
  at most 2 s, Nano decodes ~3 s of preceding audio plus the phrase. Where that has no sentence end
  between the two phrases, the previous trailing `.` is dropped and the new phrase's first letter is
  lowercased; words are not changed.
- **Second opinion (check).** Each settled phrase is queued for the 2B model in its own worker. The 2B
  model gets the same context audio and keeps the words after the cut by its own timestamps.
  - Both models share the GPU through an arbiter in which Nano always goes first. The 2B model hands
    over the GPU before every encoder layer and after every decoder step whenever Nano is waiting,
    so Nano waits at most about 7 ms.
  - `check.disagree` lists the indices into `model_text.split()` of words the 2B transcript doesn't
    support. Alignment uses difflib on lowercase alphanumerics, with hyphenated words split into parts.
  - Substitutions, deletions, and the two words on either side of a 2B insertion count as
    disagreements. Differences only in case, punctuation, or word splitting
    ("fine-tuning" / "fine tuning" / "finetuning") don't.

## API

Everything is JSON unless noted. Errors are `{"error": "..."}` with status 404 (unknown session or
segment) or 400 (bad request).

| request | response |
|---|---|
| `GET /api/health` | `{ok: true, ready, model, check_model, check_ready, port, join, context_s, revise, merge: true, typed: true, error}`. `ready` means Nano is loaded and warmed up. `check_model` is `null` with `--no-check`. `error` is the load error, if any |
| `POST /api/start` | state of a new session |
| `POST /api/audio/<sid>` | body: raw int16 little-endian, 16 kHz mono (any length, typically 250 ms). Returns the state |
| `GET /api/state/<sid>` | state |
| `POST /api/cancel/<sid>` | Removes the session from memory without saving. Subsequent requests return 404. Existing files are untouched. |
| `POST /api/stop/<sid>` | state. The rest of the audio is finalized |
| `POST /api/edit/<sid>` | body `{segment, text}`, settled segments only (409 otherwise). Returns the state. Details below |
| `POST /api/merge/<sid>` | body `{segments: [ids], text}`. The ids must be contiguous settled segments. Returns the state. Details below |
| `POST /api/typed/<sid>` | body `{after_segment: id or null, text}`. Returns the state. Details below |
| `POST /api/save/<sid>` | body `{verified}`. Returns `{saved: "<folder>"}` |
| `GET /api/segment/<sid>/<segId>` | `audio/wav` of that segment |
| `GET /api/segment/<sid>/<segId>/<word>` | WAV for a zero-based whitespace word with 120 ms margins. Returns the phrase if the word cannot be aligned. |
| `GET /api/stats` | diagnostics: 2B check GPU and wall time, check lag, Nano's GPU wait, memory, `recording` (sessions receiving audio now) |

State:

```
{id, seconds, stopped, done, decode_ms, final_decode_ms, checks_pending, ready, processed, finalizing,
 segments: [{id, start, end, text, model_text, final, unc, edited, merged, check, rev}],
 typed: [{after_segment, text}]}
```

- **Edit.** The call is cheap and idempotent: the same text again adds nothing. Edits of one segment less
  than 5 s apart are coalesced into one history entry, which keeps the first `before`, the latest
  `after`, and a count `n`.
- **Merge.** The segments become one user-owned segment that keeps the first id and spans from the
  first start to the last end. It has the user's text and `model_text` = the originals' joined.
  `edits` holds the originals' edits plus a merge record:
  `{kind: "merge", at, segments: [{id, start, end, text, model_text, unc, check, rev, edits}], before, after}`.
  Typed notes after a merged-away segment move after the merged one.
- **Typed.** Text typed without audio, placed after a segment or at the start (`after_segment: null`).
  Sending the same position again replaces the note; empty text removes it.

- `done`: stopped, and every phrase settled, including its boundary decision. 2B checks may still
  be running: keep polling until `checks_pending == 0` if you want them.
- `decode_ms`: median of Nano's last 20 calls (mostly live passes). `final_decode_ms`: median time to decode
  a settling phrase with its context. `processed`: seconds of audio voice detection has run over.
- `text`: what to show (the user's edit if any). `model_text`: Nano's text after the boundary fix.
  `edited`: the segment is user-owned (edited or merged); `merged`: it is a merge.
- `check`: `null` until the 2B model has run (normally 0.3–0.6 s after the phrase settles), then
  `{model, text, disagree: [int], ms}`.
  - `disagree` indexes `model_text.split()`, also after a user edit. Clients should ignore it when
    `edited` is true, or map it onto `model_text`.
  - `ms` is the 2B GPU time for that phrase.
- `rev`: number of times a settled segment's `text`/`model_text` was changed by the engine (the
  boundary fix). Clients that already copied settled text elsewhere can use it to patch it.

Fields only ever get added. Clients should ignore unknown keys.

## Data format

`POST /api/save` writes `~/data/second-listen/dictation/<session>/`:

- `audio.wav`: the whole session, 16 kHz mono PCM16.
- `session.json`: `{session, saved_at, model, check_model, mode: "verbatim", audio, duration, verified, split: "eval", segments, note}`.
  - Each segment has `{id, start, end, text, model_text, final, unc, edits: [{at, recording_second, before, after}], check, rev, status}`.
  - `status` is `gold` (the whole session was verified), `corrected` (the user edited this segment)
    or `unreviewed`.
- `model_unc` preserves the original confidence scores on a first edit when available.
- `typed`: `[{after_segment, text, at, label: false}]`. This is text the user typed without audio.
  **It is not a training label.**

## Limits and robustness

- Sessions are kept in memory. A session is evicted after an hour without activity, or an hour
  after creation once it is saved and finished. At most 16 sessions are kept (finished ones are
  dropped first), and a session holds at most 3 h of audio. Audio is held in a growable buffer, so
  appends don't copy the whole session.
- Nano calls run in a single worker thread and 2B calls in another. An exception in either is
  logged and the worker continues; a failed phrase is dropped.
- `max_new_tokens` is 512, enough for a 20 s phrase plus 3 s of context (about 150 tokens).
  Audio under 0.25 s, or containing non-finite samples, gives an empty phrase, which is dropped.

## Measured (M4 Pro, MLX 8-bit Nano + 4-bit 2B, `test_engine.py` on the 40 s test recording)

| | value |
|---|---|
| Nano pass (`decode_ms`, 40 s test / typical 13-session live) | ~56 ms on 40 s test; **15–32 ms** across real sessions |
| displayed audio lag | **0.00 s** median and p90 |
| final text after stop | **0.22 s** (max **0.14 s** across 13 replayed sessions) |
| 2B check with context | **~305 ms** GPU p50; ready **0.3 s** p50 and **0.5 s** p90 after settle |
| Nano's GPU wait caused by the 2B model | p50 **0.0 ms**, p99 **5.4 ms**, max **8.6 ms** |
| context decode at settle | **18–144 ms** (phrase plus up to 20 s of context) |
| GPU memory (MLX active / idle cache) | Nano 8-bit + 2B 4-bit: **1.66 GB active / 0 MB idle cache** (RSS ~150 MB idle; down from 5.9 GB MPS driver + 1.0–1.5 GB RSS) |
| WER vs offline Nano on the same file | **2.35%** |
| false sentence breaks at the 3 cuts | **0** |

Replay of the user's 13 sessions (`replay.py --fast`, pooled WER against corrected text):
- MLX (Nano 8-bit + 2B 4-bit): **3.50%** (vs PyTorch bf16 baseline **3.31%**, saved live **5.71%**); um/uh 22/21; stop→done max **0.14 s**.
