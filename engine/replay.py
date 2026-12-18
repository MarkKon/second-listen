"""Replay saved dictation sessions through a running engine and score the settled text against the
user's corrected text. Nothing is saved: the replayed sessions only live in the engine's memory.

    uv run --extra experiments engine/replay.py --port 8767 [--fast] [--json out.json] [session ...]

--fast feeds the next 250 ms chunk as soon as the engine has run its voice detection over the last one,
so phrases are cut exactly as in real time (decisions depend only on the audio, one chunk per step).
WER: transformers' EnglishTextNormalizer (which drops um/uh) + jiwer, per session and pooled.
"""
import argparse, json, re, time, urllib.request
from pathlib import Path
import numpy as np, soundfile as sf, jiwer
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

import os
DATA = Path(os.environ.get('SECOND_LISTEN_DATA', '~/data/second-listen')).expanduser() / 'dictation'
ap = argparse.ArgumentParser()
ap.add_argument('sessions', nargs='*')
ap.add_argument('--port', type=int, default=8767)
ap.add_argument('--fast', action='store_true')
ap.add_argument('--json')
A = ap.parse_args()
U = f'http://127.0.0.1:{A.port}'
N = EnglishTextNormalizer({})
FILL = re.compile(r'\b(um+|uh+)\b', re.I)


def post(p, b=b'{}'): return json.load(urllib.request.urlopen(urllib.request.Request(U + p, b, method='POST')))
def get(p): return json.load(urllib.request.urlopen(U + p))


def replay(d):
    meta = json.loads((d / 'session.json').read_text())         # read only
    ref = ' '.join(s['text'] for s in meta['segments'] if s.get('final', True))
    live = ' '.join(s['model_text'] for s in meta['segments'] if s.get('final', True))
    a, sr = sf.read(d / 'audio.wav', dtype='int16'); assert sr == 16000
    sid = post('/api/start')['id']; step = 4000; t0 = time.time()
    for i in range(0, len(a), step):
        post(f'/api/audio/{sid}', a[i:i + step].tobytes())
        if A.fast:
            n = min(len(a), i + step) / 16000
            while (s := get(f'/api/state/{sid}'))['processed'] < n - 0.03 - 1e-6: time.sleep(0.005)
        else:
            while time.time() - t0 < (i + step) / 16000: time.sleep(0.01)
    post(f'/api/stop/{sid}'); t1 = time.time()
    while not (s := get(f'/api/state/{sid}'))['done']: time.sleep(0.01)
    after_stop = time.time() - t1
    hyp = ' '.join(g['text'] for g in s['segments'])
    return dict(session=d.name, seconds=round(len(a) / 16000, 1), ref=ref, hyp=hyp, saved_live=live,
                segments=len(s['segments']), revised=sum(g['rev'] > 0 for g in s['segments']),
                wer=jiwer.wer(N(ref), N(hyp)), wer_saved_live=jiwer.wer(N(ref), N(live)),
                fillers_ref=len(FILL.findall(ref)), fillers_hyp=len(FILL.findall(hyp)),
                after_stop_s=round(after_stop, 2), decode_ms=s['decode_ms'], final_decode_ms=s['final_decode_ms'])


h = get('/api/health'); print('engine:', {k: h.get(k) for k in ('check_model', 'join', 'context_s', 'revise')})
dirs = [DATA / x for x in A.sessions] if A.sessions else sorted(p for p in DATA.iterdir() if (p / 'session.json').is_file())
res = []
for d in dirs:
    try: r = replay(d)
    except FileNotFoundError: print(d.name, 'skipped: files missing (being saved right now?)'); continue
    res.append(r)
    print(f"{r['session']} {r['seconds']:6.1f}s  WER {r['wer']:6.1%} (saved live {r['wer_saved_live']:6.1%})  "
          f"um/uh {r['fillers_hyp']}/{r['fillers_ref']}  stop->done {r['after_stop_s']:.2f}s  "
          f"live {r['decode_ms']} ms  settle {r['final_decode_ms']} ms  segs {r['segments']} revised {r['revised']}", flush=True)
pooled = jiwer.wer([N(r['ref']) for r in res], [N(r['hyp']) for r in res])
pooled_live = jiwer.wer([N(r['ref']) for r in res], [N(r['saved_live']) for r in res])
print(f"POOLED WER {pooled:.2%} (saved live {pooled_live:.2%}); um/uh {sum(r['fillers_hyp'] for r in res)}/"
      f"{sum(r['fillers_ref'] for r in res)}; stop->done max {max(r['after_stop_s'] for r in res):.2f}s")
print(json.dumps(get('/api/stats')))
if A.json: Path(A.json).write_text(json.dumps(dict(health=h, pooled=pooled, sessions=res), indent=1))
