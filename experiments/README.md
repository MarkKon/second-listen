# Speech recognition experiments

These are research scripts and historical measurements on one speaker. Some scripts read local
TypeWhisper history, private recordings or a patched Moonshine build. The checkout contains
neither those inputs nor trained weights. See [the pilot notes](moonshine/entropy-notes.md)
for the original environment. Keep generated reports private because they can embed audio.

From the repository root, install the optional tools with `uv sync --locked --extra experiments`.
Use `cohere/` for model comparisons and LoRA checks, and `moonshine/` for entropy extraction
and calibration. For the current runtime measurements, see [the engine](../engine/README.md#measured-m4-pro-mlx-8-bit-nano--4-bit-2b-test_enginepy-on-the-40-s-test-recording).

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

## Research ideas

1. Collect about an hour of verified speech: ~25 min as a held-out test set (including terms never seen in training), and the rest for training.
2. LoRA-fine-tune Nano, with a learning curve over 10 / 20 / 40 / 80 min. Replay general speech to avoid forgetting, and use 2B labels on the 3.8 h of older dictations only where the models agree.
3. Calibrate the highlights against real corrections, possibly with a small learned uncertainty estimator.
4. iPhone app.
