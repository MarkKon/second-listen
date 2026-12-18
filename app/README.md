# Second Listen (macOS menu bar app)

A native dictation app around the local transcription engine (`http://127.0.0.1:8766`).
Press **⌥Space**, talk, press **⌥Space** again: the text is on the clipboard.

## Build and launch

Follow the [first-run instructions](../README.md#first-run) for dependencies and models.
The commands below run from `app/`.

```sh
./build.sh                          # swift build -c release + .app bundle + ad-hoc codesign
open "build/Second Listen.app"
```

No Xcode needed (Swift Package Manager only). macOS 14 or later. For a standard installation,
move the built app to Applications and keep the project folder in place for the local engine.
Alternatively, use [the standalone build](../README.md#first-run) to run without the checkout.
Open Second Listen from Applications or Spotlight to show Settings. Closing Settings removes
the Dock icon and keeps dictation available from the menu bar. To start quietly at login, add
the installed app under System Settings › General › Login Items. For a manual background launch,
use `open "/Applications/Second Listen.app" --args --background` while the app is stopped.

The app is ad-hoc signed, so macOS may ask for microphone access again after each rebuild.

## Using it

- **Menu bar icon**: waveform = ready, hourglass = engine loading, red = recording, waveform with
  exclamation mark = engine not reachable, checkmark bubble = ready to review. The menu shows
  active model precision and MLX memory. Switch presets or toggle Second Opinion directly there.
  After stopping, review, verify, save unverified, or discard from the menu. Copy Last Transcript
  and Copy Recent retrieve closed takes, including typed notes. Clearing recent transcripts only
  empties the in-memory list. The list also clears when you quit.
- **⌥Space** starts. Press it again to stop. The global shortcut uses Carbon `RegisterEventHotKey`,
  which needs no Accessibility permission.
- **Esc while recording or finishing** immediately cancels the take, releases the mic
  and hides the panel. Nothing is copied, pasted, saved or added to Recent. Use
  **Cancel Dictation** in the menu if another app owns Escape. Once the transcript
  is ready, Esc keeps the existing save-unverified behavior.
- **Overlay** (top centre, floats over everything, never takes focus by itself): grey text is still
  changing, normal text is settled.
  - yellow background: the model was unsure (≥ 1 bit, at most 3 words per phrase; hover for bits)
  - purple dotted underline: the second-opinion model heard something else (`check.disagree`; hover
    to see what it heard)
  - thin green underline: a phrase you changed
  - blue text: text you typed outside any phrase (no audio behind it)

### Fixing: just type

The transcript is ordinary editable text. Click into it (the overlay then has keyboard focus) and
type, delete, select, or double-click a word, as in any editor. There is nothing to confirm, and
dictation continues meanwhile.

- A phrase you type in becomes **yours**: the engine never overwrites it again. Its new text is sent to
  the engine 0.8 s after your last keystroke, and right away when you finish.
- **Grey text is read-only** until it settles, which happens within about a second of a pause.
- **Typing at the very end**, after grey text or after a space at the end, adds typed text. It goes
  into the clipboard and is never a training label. It is sent to the engine (`/api/typed`) only if
  `/api/health` says `"typed": true`.
- **An edit across two phrases** (a selection over a phrase boundary, or deleting the space between
  them) merges them through `/api/merge` if the engine reports `"merge": true`. Otherwise it is
  refused with a beep.
- **⌃⌥R** enters review from another app once the transcript is finished. **Tab / ⇧Tab** in the
  editor select the next / previous settled highlight or dispute, wrapping at either end. Type
  directly over a selection. Remaining review items in that phrase stay available.
- **⌥↩** takes the alternative shown in the footer for the selected span or the word under the
  caret. This uses the ordinary edit path and history. The app aligns words locally and offers
  substitutions and insertions only where the engine flags disagreement. For a deletion or an
  unclear match, use normal editing. No automatic changes are made.
- **Option-click** a settled word to hear it with a short margin. If alignment fails,
  the engine returns the full phrase. Ordinary clicks still position the caret.
- **⌥R** replays the phrase under the cursor. Late second opinions can add underlines for up
  to 20 seconds while the panel stays open. Copying never waits for them.
- **⌘Z** and **⇧⌘Z** undo and redo your edits independently of live model updates.
  A merge starts a new edit history for those phrases. Undo restores the previous
  wording in the combined audio span. **Return** does nothing in the text.

### Finishing: one key

When you stop, the overlay waits until the last phrase has settled (usually under half a second),
then **copies the text to the clipboard** ("Copied ✓"). Automatic paste is off by default. Automatic copies
and recent copies remove common spoken fillers, short repetitions and some false starts.
Typed notes, the visible transcript and saved training labels stay unchanged. Fixes copy again.
Choose **Copy Original** in the menu to use the displayed wording for the rest of this take,
or **Copy Recent → Copy Original** after closing. Then press one key:

| key | effect |
|---|---|
| **⌥Space** (again) or **⌘↩** | all correct: save as verified ground truth, copy, close |
| **esc** | save unverified, copy, close |
| **⌘⌫** in the focused editor, or **Discard Without Saving** in the menu | close without saving, recovery or a recent entry |

Discard Without Saving is for completed takes. The clipboard still contains the already copied text.
The app skips `/api/save` entirely. The unsaved audio and edits stay in engine memory until eviction
or engine shutdown. No ground-truth directory is created. Closing immediately releases panel focus.

You don't need to click the overlay first: while a finished dictation is on screen, esc and ⌘↩ are
registered as global shortcuts along with the review shortcut (Carbon, no Accessibility). They are unregistered as soon as it closes,
so other apps get those keys back. Pressing ⌥Space twice quickly stops and accepts in one go. The
overlay also closes itself, like esc, after 12 s without interaction (not while the mouse is over it
or while you are typing in it). The next ⌥Space starts a new dictation.

## History and preferences

Open **History & Statistics** from the menu to search saved sessions, copy the original
text including typed notes, or reveal the session folder. Refresh after new saves.
The view reads local files without building a separate index. Clearing Recent leaves
saved sessions intact. Verified minutes reflect whole recordings including pauses.
Word error rate compares model output with verified wording per phrase, ignoring case,
punctuation and typed notes. This estimate includes stylistic changes and can miss
unnoticed mistakes. It differs from the offline replay benchmark.

In **Settings → Dictation & Review**, choose a microphone or follow the system default.
The meter shows the live input level. Enable **Auto-Paste on Stop** from the waveform
menu or Settings and grant macOS Accessibility access when prompted. To review first,
leave it off and choose **Paste into [app]** from the menu after editing. This returns
to the app that was frontmost at the start of dictation and sends ⌘V. Each manual
paste inserts again, so it can duplicate text already pasted.

Automatic paste sends ⌘V once on stop if the
original app is still active, the editor is unfocused and Accessibility is enabled.
It targets the current selection in that app, which may have changed. Later edits
update the clipboard only.

Enter dictionary suggestions one per line, e.g. `low rah = LoRA`. The first matching
rule wins for overlapping spans. Teal underlines identify case-insensitive matches
in settled speech. **Tab** visits suggestions and **⌥↩** accepts one as a normal edit.
The dictionary never silently rewrites a transcript or changes decoding.

Under **Models & Memory**, open the versions folder and add a uniquely named folder
for each merged Nano checkpoint. Include `model.safetensors`, `config.json`,
`tokenizer.json` and `alignment_tokenizer/tokenizer.json`. Use letters, digits,
underscores, dots and hyphens, beginning with a letter or digit. Select a version
and Apply, or select **Original Nano** to roll back. Switches wait for idle and warm
the replacement before use. Keep the original folder for each version unchanged.

## Engine

On launch, and when you start dictating, the app checks `GET /api/health`. If the engine doesn't
have that route, the app uses `GET /` instead. If nothing answers, the app starts the engine itself:

```
<projectRoot>/.venv/bin/python <projectRoot>/engine/server.py
```

Recording begins as soon as the microphone is available. “Buffering locally” means you can
keep speaking while the engine starts or reconnects. Stop still turns off the microphone.
The engine's output goes to `~/Library/Application Support/Second Listen/engine.log`. On quit,
the app stops the engine only if the app started it.

## Settings

Open **Settings…** from the waveform menu. **Apply** saves all panes together and **Revert**
discards unsaved edits. Menu changes take effect immediately.

- **Models & Memory** includes Light (8-bit Nano only), Balanced (8-bit Nano and a 4-bit 2B
  check) and Max Quality (8-bit Nano and a 6-bit 2B check). These are precision presets.
  Their memory estimates are approximate. The meter compares live MLX allocations to peak
  allocations since launch. Cached buffers and process RSS are separate readings and can overlap.
  When a Nano swap is pending, finish the active take. 2B can switch while you speak.
- **Transcription** controls how often Nano tries to update the live text, how much prior speech
  it can use, whether it can revise words and whether to check phrase breaks.
- **Dictation & Review** records both shortcuts. Click a shortcut, press the combination, then
  Apply. The × disables the review shortcut. This pane also controls highlights, auto-hide
  and how many transcripts to keep. Reducing the count removes older in-memory entries immediately.
- **Advanced** includes the engine connection, Python, project and session paths, custom command
  and file shortcuts. Relaunch for connection and launch changes so outstanding saves stay with
  their original engine. Automatic launch uses the configured local port and sessions folder.
  A custom command supplies its own flags. If an external engine differs, use Apply to sync it.
  Engines on nondefault ports log to `engine-<port>.log`.

The app stores preferences in `~/Library/Application Support/Second Listen/settings.json`.
Relaunch after editing that file by hand. Older files get the Balanced defaults.

| key | default | |
|---|---|---|
| `hotkey` | `option+space` | e.g. `ctrl+shift+d`, `cmd+option+f5` (the Settings window can record one) |
| `engineURL` | `http://127.0.0.1:8766` | |
| `engineCommand` | `[]` | full command as a list; empty = automatic (see above) |
| `enginePython`, `projectRoot` | this project | used by the automatic command |
| `sessionsFolder` | `~/data/second-listen/dictation` | automatic engine output and Open Sessions Folder |
| `model` | Balanced | keys match [the engine configuration](../engine/README.md#live-configuration) |
| `uncertaintyThreshold` | `1.0` | bits |
| `maxHighlightsPerPhrase` | `3` | |
| `reviewHotkey` | `ctrl+option+r` | temporary shortcut on the finished panel, empty string disables |
| `recentCount` | `5` | in-memory transcript history, 0 disables, maximum 20 |
| `autoHideSeconds` | `12` | 0 = never |

The app's own log: `~/Library/Application Support/Second Listen/app.log`.

## Audio

`AVAudioEngine` with one input tap that is installed once and reused for every take. Between takes the
engine is stopped (the microphone indicator goes off), and each take starts with an empty buffer and
a fresh `AVAudioConverter` (to 16 kHz mono). Every tap buffer is converted once, and each converted
sample is buffered locally in RAM until save or discard (about 1.9 MB per minute). The app sends
little-endian int16 every ~250 ms, checks received duration after interrupted uploads, and replays
the buffer into a fresh session if the server loses an untouched take. If the input device changes,
the tap is rebuilt for the new format.

### Recovery

If the engine loses an edited session, recording continues locally. Close after stopping to keep
the audio and partial text separately. If the engine stays offline after Stop, choose **Keep in
Recovery and Close** in the menu. Quitting gives finishing five seconds before the same fallback.
A failed edit, mismatched final phrase texts or a failed save also triggers recovery. The app
checks phrase texts before saving and never reapplies old edits to freshly segmented audio.

**Open Recovery Folder** appears when available. Each recovered microphone take has an
`audio.wav` and `transcript.txt` under `~/Library/Application Support/Second Listen/Recovery/`.
These are outside training data and stay until manually removed. A failed save response can mean
the server saved successfully, so check before importing. Force quit, crashes or disk errors can
still lose data. File-based tests skip recovery writes.

## Testing without a microphone

Run `./test.sh` for the standalone Swift suites. The following optional end-to-end test uses the real app.

```sh
"build/Second Listen.app/Contents/MacOS/SecondListen" --test-audio ~/data/second-listen/test/1356.wav \
    [--test-snapshots DIR] [--test-edit-during OPS] [--test-edit OPS] [--test-finish verify|close|hotkey|discard] [--test-quit]
```

`--test-audio` (or `SECOND_LISTEN_TEST_AUDIO=…`) streams a 16 kHz wav in real time through the same
conversion, chunking and HTTP path as the microphone. When the file ends, the app stops as if you had
pressed the shortcut. `--test-snapshots` writes PNGs of the overlay (no Screen Recording permission
needed).

- `OPS` is a list like `"parking lot=>parking-lot||$END=> typed text"`. Each op selects the text
  before `=>` and types the text after it, through the same path as the keyboard. `$END` puts the
  cursor at the very end, and `$BOUNDARY` selects across the first phrase boundary.
  Single-quote operations in the shell, e.g. `'$NEXT=>||$PREV=>||$ALT=>||$ACCEPT=>'` to navigate,
  select the first available alternative and accept it.
- `--test-edit-during` runs the ops 20 s into recording; `--test-edit` runs them after finishing.
- `--test-finish` simulates verification, closing, the hotkey or discard.
- `--test-quit` closes (saving unverified) and quits.

Tests overwrite the clipboard. Except for discard, they save real sessions. Match the TEST sid
and timestamp in the log before removing only your own test sessions.
Test-only environment overrides include `SECOND_LISTEN_ENGINE_URL`, `SECOND_LISTEN_ENGINE_COMMAND`
and `SECOND_LISTEN_THRESHOLD`.

## Source map

`Sources/SecondListen/`: `AppDelegate` (menu bar, launch, quit), `DictationController` (session flow),
`Overlay` (panel, transcript rendering, in-place fixing), `Review` (span alignment), `Recovery` (local WAV and text), `AudioCapture`, `EngineClient` (HTTP API),
`EngineManager` (health, start/stop engine), `HotKey` (Carbon), `Settings`, `SettingsWindow`,
`EngineConfiguration` (model presets), `ClipboardTranscript` (copy-only cleanup).
