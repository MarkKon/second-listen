<img src="icon.png" width="72" alt="">

# Second Listen

Dictate on an Apple silicon Mac, edit the live transcript and copy it with **⌥Space**.
A small model transcribes as you speak. A second model checks settled phrases and
underlines disagreements. Audio and corrections stay local by default. You can use
saved corrections for evaluation or fine-tuning. The app does not train automatically.

## First run

Use macOS 14 or newer, Swift 6 Command Line Tools (`xcode-select --install`) and
[uv](https://docs.astral.sh/uv/). Run these commands from the repository root.
uv selects Python 3.12.

```sh
make models    # install the runtime and download both Cohere models once
make run       # build, sign and open Second Listen
```

Allow microphone access. Press **⌥Space** to start, speak, then press **⌥Space** again
to copy. Paste with **⌘V**, or enable **Auto-Paste on Stop** in the menu bar
and grant Accessibility access. **Esc** during recording or finalization cancels
without copying or saving. Press **⌘↩** to mark the take verified or **Esc** to save
it unverified. See the [app guide](app/README.md) for review, discard and installation.

For a self-contained local installation, run `make standalone` after downloading the models.
Copy `app/build/standalone/Second Listen.app` to Applications. This ad-hoc signed build
includes Python, the engine and both models (about 5.2 GB). Keep it private.
The build requires a uv-managed Python 3.12. A configured custom engine command takes
precedence over the bundled runtime.

For the smaller development build, keep the checkout in place after installing the app. If you move it, update both the
project folder and Python path under **Settings → Advanced**. The engine starts offline
and reads model files from the Hugging Face cache.

## Updating the installed app

Run **`make update`** from the checkout you want to install. It builds the local
source, preserves a standalone installation if present, verifies the staged app,
quits Second Listen gracefully and reopens it in the menu bar. The first install
uses the smaller build in `/Applications`. Finish reviewing any active take first.
Quitting saves unfinished dictation as unverified and clears in-memory Recent.
Saved sessions and settings remain in place. macOS may ask for microphone access again.

## Development

Run `make` to list commands. **`make test`** installs locked dependencies and runs Swift
and Python tests without model downloads, a microphone or personal data. **`make build`**
creates `app/build/Second Listen.app`. To test live model changes after `make models`,
supply a 16 kHz mono WAV with speech in the first six seconds.

```sh
SECOND_LISTEN_TEST_AUDIO=/path/to/speech.wav make integration
```

## Parts

| Folder | What it is |
|---|---|
| `app/` | **Second Listen.app**: Swift menu bar app. ⌥Space starts and stops dictation in a floating overlay, and you edit the text directly while you talk. The text goes to the clipboard. No Accessibility permission needed. See [app/README.md](app/README.md). |
| `engine/` | Local transcription server on `127.0.0.1:8766`. It runs Cohere Transcribe 2 Nano live, with context decoding and per-word uncertainty, plus Cohere Transcribe 2 (2B) as a second opinion. The app starts and owns it. See [engine/README.md](engine/README.md). |
| `recorder/` | Read-aloud recorder on `127.0.0.1:8765`. It shows a prompt sentence, you read it, and it saves the audio and text. `prompts.jsonl` targets technical vocabulary, numbers and negations. |
| `experiments/` | [Research notes and results](experiments/README.md) cover model comparisons (`cohere/`), LoRA feasibility (`cohere/ft_check.py`), and the Moonshine logit/entropy pilot (`moonshine/`). |

## Data (private, outside git)

By default, recordings and datasets live in **`~/data/second-listen`**. Override the default with `SECOND_LISTEN_DATA`. App settings, logs and [recovery files](app/README.md#recovery) live separately in `~/Library/Application Support/Second Listen/`.

```
~/data/second-listen/
  dictation/<session>/   audio.wav + session.json (per phrase: model text, your text, edits, uncertainty, 2B check)
  read-aloud/            audio/*.wav + manifest.jsonl (prompt, what was actually said)
  test/1356.wav          optional local integration fixture
  experiments/           model outputs, transcripts and logit traces from the experiments
```

Session labels:
- `gold`: you confirmed the whole dictation.
- `corrected`: you edited this phrase.
- `unreviewed`: model text only.

Typed text without audio is stored with `label: false`. Everything defaults to `split: "eval"`: the first goal is a held-out test set.
