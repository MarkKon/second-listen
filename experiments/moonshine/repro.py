"""Diagnostic assertion. Expected to fail on Moonshine Voice 0.1.6."""
from pathlib import Path
import sqlite3, wave
import numpy as np
from moonshine_voice import Transcriber, ModelArch, get_model_for_language

root = Path.home() / "Library/Application Support/TypeWhisper"
db = sqlite3.connect((root/"history.store").as_uri()+"?mode=ro", uri=True)
name, = db.execute("SELECT zaudiofilename FROM ztranscriptionrecord WHERE z_pk=1356").fetchone()
with wave.open(str(root/"audio"/name)) as f:
    samples = np.frombuffer(f.readframes(f.getnframes()),dtype="<i2")/32768
model = Transcriber(*get_model_for_language("en", ModelArch.SMALL_STREAMING,
                    include_word_timestamps=True), options={"word_timestamps":"true"})
words = [w for line in model.transcribe_without_streaming(samples.tolist()).lines for w in line.words]
print(len(words),set(w.confidence for w in words))
assert words and any(w.confidence != 1 for w in words), "All scores 1.0"
