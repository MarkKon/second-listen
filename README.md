# Second Listen

A personal speech-to-text setup that keeps improving on one voice. You dictate with a global shortcut, see the
transcript live, fix mistakes as they appear, and every correction becomes training data for a model fine-tuned on
your speech.

Everything runs locally on an Apple-silicon Mac. Audio and transcripts never leave the machine.

## Parts

| Folder | What it is |
|---|---|
| `app/` | **Second Listen.app**: Swift menu bar app. ⌥Space starts and stops dictation in a floating overlay, and you edit the text directly while you talk. The text goes to the clipboard. No Accessibility permission needed. See [app/README.md](app/README.md). |
| `engine/` | Local transcription server on `127.0.0.1:8766`. It runs Cohere Transcribe 2 Nano live, with context decoding and per-word uncertainty, plus Cohere Transcribe 2 (2B) as a second opinion. The app starts and owns it. See [engine/README.md](engine/README.md). |
| `recorder/` | Read-aloud recorder on `127.0.0.1:8765`. It shows a prompt sentence, you read it, and it saves the audio and text. `prompts.jsonl` targets technical vocabulary, numbers and negations. |
| `experiments/` | How we got here: model comparisons (`cohere/`), LoRA feasibility (`cohere/ft_check.py`), and the Moonshine logit/entropy pilot (`moonshine/`). |

## Data (private, outside git)

Everything personal lives in **`~/data/second-listen`**. You can override the location with `SECOND_LISTEN_DATA`.

```
~/data/second-listen/
  dictation/<session>/   audio.wav + session.json (per phrase: model text, your text, edits, uncertainty, 2B check)
  read-aloud/            audio/*.wav + manifest.jsonl (prompt, what was actually said)
  test/1356.wav          test recording used by the engine and app tests
  experiments/           model outputs, transcripts and logit traces from the experiments
```

Session labels:
- `gold`: you confirmed the whole dictation.
- `corrected`: you edited this phrase.
- `unreviewed`: model text only.

Typed text without audio is stored with `label: false`. Everything defaults to `split: "eval"`: the first goal is a held-out test set.

## Setup and running

```sh
uv sync --extra experiments          # Python 3.12, PyTorch (MPS), transformers 5.27
cd app && ./build.sh && open "build/Second Listen.app"     # starts the engine itself
open "recorder/Open recorder.command"                        # read-aloud recorder
```

The models (`CohereLabs/cohere-transcribe-2.0-nano`, `CohereLabs/cohere-transcribe-2.0`) must already be in the Hugging Face cache, because the engine runs offline. Fetch them once with `uv run hf download <id>`.

## What we know so far (December 2026)

**Accuracy on Konstantin's voice:**
- On 100 natural dictations, Nano, 2B and Parakeet TDT v3 agree with each other to within about 2% of words, while Moonshine Small disagrees with them on 6.5%.
- On read-aloud prompts (17 takes), the word error rate was:
  - Parakeet 8.8%
  - Nano 6.0%
  - 2B 4.6%
- The remaining errors are almost all vocabulary: Euler–Maruyama, Lévy areas, LoRA, lean adjoint.

**Live dictation:**
- Decoding each settled phrase with up to 20 s of preceding speech cuts word error from 8.0% to 3.0% on real sessions.
- Without that context, short phrases ("So", "I did") lose it and errors like "Slickest window" appear.

**Uncertainty:**
- Moonshine's word confidence is hard-coded to 1.0. Its decoder logits give AUROC 0.90 instead.
- For Nano, the maximum token entropy over a word's letter/digit tokens flagged 8% of words and caught 6 of 7 read-aloud errors at ≥ 1 bit.
- In live sessions Nano made confident mistakes that the 2B second opinion caught. That's why both signals are shown.

**Fine-tuning:**
- LoRA on Nano (r = 16, attention projections) trains on the M4 Pro at about 1.3 s per step with a batch of 8, using ~9 GB.
- Full fine-tuning doesn't fit in 24 GB and needs the cluster.

## Next

1. Collect about an hour of verified speech: ~25 min as a held-out test set (including terms never seen in training), and the rest for training.
2. LoRA-fine-tune Nano, with a learning curve over 10 / 20 / 40 / 80 min. Replay general speech to avoid forgetting, and use 2B labels on the 3.8 h of older dictations only where the models agree.
3. Calibrate the highlights against real corrections, possibly with a small learned uncertainty estimator.
4. iPhone app.
