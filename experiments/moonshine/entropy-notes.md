# Moonshine Small entropy pilot

The scratch directory includes a built macOS arm64 runtime in build/python. Run from here with the existing virtual environment.

```sh
.venv/bin/python verify.py
.venv/bin/python metrics.py
.venv/bin/python entropy_view.py
```

To repeat inference, move traces.jsonl aside first. The extractor resumes by clip ID and assumes no changes to the model, settings or input data. Run VECLIB_MAXIMUM_THREADS=1 .venv/bin/python extract.py. Uses local TypeWhisper read-only through record 1356 and speech.parquet from [LibriSpeech dummy](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/blob/main/clean/validation-00000-of-00001.parquet). No audio uploaded. Keep JSONL, binary and HTML private. The HTML embeds the three recordings. The viewer generator uses the existing review-prototype.html. The metrics script uses feature 0 for maximum lexical token entropy, 1 for first lexical token entropy, 2 for maximum 1 minus winning probability. The CI is a clip bootstrap of precision gain over random positions in the same clip, not uncertainty across speakers.

## Build and extraction

Upstream d8d8fa29d05ca67441a7719e70099f9f48917a93 (v0.1.6), logits.patch applied in .upstream. On macOS arm64, retrieve real LFS files for community1_cpp_annote_embedded.cpp and zipvoice-voices-data.cpp, and put the wheel's libonnxruntime.1.23.2.dylib at core/third-party/onnxruntime/lib/macos/arm64/. Use cmake -S .upstream/core -B build -DCMAKE_BUILD_TYPE=Release and cmake --build build --target moonshine -j 8. Copy the installed moonshine_voice package into build/python and replace only that copy's libmoonshine.dylib with the build output. Dependencies in entropy-requirements.txt. Quantized English small-streaming-en, quantized_26_11_02, with attention decoder and word timestamps. Greedy offline, no keyterms, speculative decoding off.

The instrumented runtime dumps full 32,768-way pre-softmax rows. example-logits.bin contains clip 1356. Each record is four little-endian int32 values (step, chosen token, vocabulary size, piece byte count), the piece bytes, then float32 logits. extract.parse reads these, checks every argmax, and computes base-2 Shannon entropy at temperature 1. Other raw arrays are temporary. traces.jsonl stores token pieces, IDs, entropy, 1 minus top probability, word scores, error indices and missing counts. Word segmentation uses the tokenizer's leading space marker and segment starts. Two personal clips differed from reported word timings only by trailing punctuation. Accept matching normalized words or normalized line text. The three demo clips match the original wheel word for word including punctuation.

## Interpretation

Separate the three demonstration clips from the 100 sampled natural recordings of 3–40 seconds (seed 18) and the 73 single-speaker read clips. Align lowercased ASCII alphanumeric runs after removing apostrophes, treating hyphens as spaces. Split parts inherit the same word scores. Formatting, numbers and alignment ambiguity can produce apparent errors. Each emitted substitution or extra word is positive. Missing words are counted separately. No independent manual labels on personal data. Average precision and AUROC pool emitted words. Review at most two highest scores per clip. Thresholds explored after seeing the results need validation on new data. No model was trained.
