"""Run several ASR models on the same clips; append to hyps.jsonl (resumes).

Usage: .venv/bin/python run_models.py MODEL [MODEL ...]
Models: cohere-nano cohere-2b parakeet moonshine-tiny moonshine-small moonshine-medium
Clips: the 100 personal clips + 3 case clips + 928 from the entropy pilot (ids taken
from ../traces.jsonl), and the 73 LibriSpeech clips. Everything local.
"""
import io, json, sqlite3, sys, time
from pathlib import Path
import numpy as np, soundfile as sf, pyarrow.parquet as pq

HERE = Path(__file__).parent
import os
EXP = Path(os.environ.get('SECOND_LISTEN_DATA', '~/data/second-listen')).expanduser() / 'experiments'
WAVS = EXP / 'cohere/wav'; WAVS.mkdir(parents=True, exist_ok=True)
OUT = EXP / 'cohere/hyps.jsonl'


def clips():
    root = Path.home() / 'Library/Application Support/TypeWhisper'
    db = sqlite3.connect((root / 'history.store').as_uri() + '?mode=ro', uri=True)
    rows = {i: (root / 'audio' / f, t) for i, f, t in db.execute(
        'select z_pk,zaudiofilename,zrawtext from ztranscriptionrecord where zaudiofilename is not null')}
    traces = [json.loads(l) for l in open(EXP / 'moonshine/traces.jsonl')]
    ids = [r['id'] for r in traces if r['kind'] in ('personal', 'case')] + [928]
    for i in dict.fromkeys(ids):
        p, t = rows[i]
        kind = next((r['kind'] for r in traces if r['id'] == i), 'case')
        yield dict(id=i, kind=kind, path=str(p), parakeet_typewhisper=t)
    for d in pq.read_table(EXP / 'moonshine/speech.parquet').to_pylist():
        p = WAVS / f"{d['id']}.wav"
        if not p.exists():
            a, sr = sf.read(io.BytesIO(d['audio']['bytes'])); sf.write(p, a, sr)
        yield dict(id=d['id'], kind='read', path=str(p), reference=d['text'])


def load(name):
    if name.startswith('cohere'):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        mid = {'cohere-nano': 'CohereLabs/cohere-transcribe-2.0-nano', 'cohere-2b': 'CohereLabs/cohere-transcribe-2.0'}[name]
        proc = AutoProcessor.from_pretrained(mid)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(mid, dtype=torch.bfloat16).to('mps').eval()
        def f(path):
            a, sr = sf.read(path, dtype='float32'); assert sr == 16000
            x = proc.apply_transcription_request(a, language='en', transcript_mode='verbatim').to('mps', dtype=model.dtype)
            with torch.inference_mode():
                out = model.generate(**x, max_new_tokens=512)
            return proc.decode(out, skip_special_tokens=True, audio_chunk_index=x['audio_chunk_index'])[0]
        return f
    if name == 'parakeet':
        import parakeet_mlx
        model = parakeet_mlx.from_pretrained('mlx-community/parakeet-tdt-0.6b-v3')
        return lambda path: model.transcribe(path).text
    if name.startswith('moonshine'):
        from moonshine_voice import Transcriber, ModelArch, get_model_for_language
        arch = {'moonshine-tiny': ModelArch.TINY_STREAMING, 'moonshine-small': ModelArch.SMALL_STREAMING,
                'moonshine-medium': ModelArch.MEDIUM_STREAMING}[name]
        model = Transcriber(*get_model_for_language('en', arch))
        def f(path):
            a, sr = sf.read(path, dtype='float32'); assert sr == 16000
            return ' '.join(l.text for l in model.transcribe_without_streaming(a.tolist()).lines)
        return f
    raise SystemExit(f'unknown model {name}')


if __name__ == '__main__':
    done = {(r['model'], r['id']) for r in map(json.loads, open(OUT))} if OUT.exists() else set()
    items = list(clips())
    for name in sys.argv[1:]:
        f = load(name)
        f(items[0]['path'])  # warm-up, not timed
        with open(OUT, 'a') as out:
            for c in items:
                if (name, c['id']) in done: continue
                t0 = time.perf_counter(); text = f(c['path']); dt = time.perf_counter() - t0
                dur = sf.info(c['path']).duration
                print(json.dumps(dict(model=name, id=c['id'], kind=c['kind'], text=text, seconds=dt, audio_seconds=dur,
                                      **{k: c[k] for k in ('parakeet_typewhisper', 'reference') if k in c})), file=out, flush=True)
        print(name, 'done', flush=True)
