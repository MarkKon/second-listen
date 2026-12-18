"""End-to-end test of a running engine: stream a wav in real time, like the app does, and check the result.

    uv run engine/test_engine.py ~/data/second-listen/test/1356.wav --port 8767

Asserts: transcript non-empty and within 5% word error of an offline Nano transcript of the same audio,
lag reasonable, `check` on every settled segment, save writes a session (the test session folder is deleted
afterwards). Also reports phrase boundaries with a sentence break that the offline transcript doesn't have.
"""
import argparse, json, re, shutil, sys, time, urllib.request
from pathlib import Path
import numpy as np, soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument('wav')
ap.add_argument('--port', type=int, default=8767)
ap.add_argument('--max-wer', type=float, default=0.05)
ap.add_argument('--check-timeout', type=float, default=60)
ap.add_argument('--json', help='also write the results here')
A = ap.parse_args()
U = f'http://127.0.0.1:{A.port}'


def post(p, b=b'{}'): return json.load(urllib.request.urlopen(urllib.request.Request(U + p, b, method='POST')))
def get(p): return json.load(urllib.request.urlopen(U + p))
def norm_words(t): return [w for w in (re.sub(r'[^0-9a-z]', '', w.lower()) for w in t.split()) if w]


h = get('/api/health'); t = time.time()
while not h['ready']:
    assert time.time() - t < 120, 'engine not ready after 120 s'
    time.sleep(0.5); h = get('/api/health')
print('health:', h)

a, sr = sf.read(A.wav, dtype='int16'); assert sr == 16000 and a.ndim == 1, 'need 16 kHz mono'
sid = post('/api/start')['id']
t0 = time.time(); step = 4000; lags = []
for i in range(0, len(a), step):
    post(f'/api/audio/{sid}', a[i:i + step].tobytes())
    while time.time() - t0 < (i + step) / 16000: time.sleep(0.01)
    s = get(f'/api/state/{sid}')
    if s['segments']: lags.append((i + step) / 16000 - s['segments'][-1]['end'])
post(f'/api/stop/{sid}'); t1 = time.time()
while not (s := get(f'/api/state/{sid}'))['done']:
    assert time.time() - t1 < 30, 'not done 30 s after stop'
    time.sleep(0.05)
final_after_stop = time.time() - t1
while (s := get(f'/api/state/{sid}'))['checks_pending'] and time.time() - t1 < A.check_timeout: time.sleep(0.1)
checks_after_stop = time.time() - t1
stats = get('/api/stats')

segs = s['segments']
text = ' '.join(g['text'] for g in segs)
print(f'\n{len(segs)} segments; done {final_after_stop:.2f}s after stop, checks {checks_after_stop:.2f}s after stop')
for g in segs:
    c = g.get('check') or {}
    flag = ' '.join(f'[{w}]' if i in c.get('disagree', []) else w for i, w in enumerate(g['model_text'].split()))
    print(f"[{g['start']:5.1f}-{g['end']:5.1f}] {flag}")
    if c and c['disagree']: print(f"{'':14}2B: {c['text']}")

# offline reference: Nano on the whole file, in this process (after streaming, so it doesn't compete for the GPU)
sys.path.insert(0, str(Path(__file__).parent))
from server import Asr, NANO_ID
import jiwer
ref = Asr(NANO_ID).transcribe(a.astype(np.float32) / 32768, scores=False)[0]
wer = jiwer.wer(' '.join(norm_words(ref)), ' '.join(norm_words(text)))
print(f'\noffline Nano: {ref}\n')

# sentence breaks at phrase boundaries, compared with the offline transcript
rw, k = ref.split(), 0
import difflib
sw = [w for g in segs for w in g['text'].split()]
bounds = np.cumsum([len(g['text'].split()) for g in segs])[:-1]          # index of first word of each later segment
m = {}
for i, j, n in difflib.SequenceMatcher(None, [re.sub(r'[^0-9a-z]', '', w.lower()) for w in sw],
                                       [re.sub(r'[^0-9a-z]', '', w.lower()) for w in rw], autojunk=False).get_matching_blocks():
    for d in range(n): m[i + d] = j + d
brk = lambda w: bool(re.search(r'[.?!]["\')\]]*$', w))
false_breaks = missed = aligned = 0
for b in bounds:
    if b - 1 not in m: continue
    aligned += 1
    sb, rb = brk(sw[b - 1]), brk(rw[m[b - 1]])
    false_breaks += sb and not rb; missed += rb and not sb

lag = dict(median=round(float(np.median(lags)), 2), p90=round(float(np.percentile(lags, 90)), 2))
res = dict(segments=len(segs), wer_vs_offline=round(wer, 4), lag_s=lag, final_after_stop_s=round(final_after_stop, 2),
           decode_ms=s['decode_ms'], boundaries=len(bounds), boundaries_aligned=aligned,
           false_sentence_breaks=int(false_breaks), missed_sentence_breaks=int(missed),
           breaks_in_stream=sum(brk(sw[b - 1]) for b in bounds), stats=stats, text=text, offline=ref)
print(json.dumps({k: v for k, v in res.items() if k not in ('text', 'offline')}, indent=1))

def seg_of(st, i): return next(g for g in st['segments'] if g['id'] == i)


# a user edit keeps the 2B check (it refers to model_text) and drops the scores
g0 = segs[0]
e = seg_of(post(f'/api/edit/{sid}', json.dumps({'segment': g0['id'], 'text': g0['text'] + ' EDITED'}).encode()), g0['id'])
assert e['edited'] and e['text'].endswith('EDITED') and e['model_text'] == g0['model_text'] and e['unc'] is None
assert e['check'] == g0['check'], 'edit dropped check'
# debounced live editing: the same text again is a no-op, quick successive edits are one history entry
for t in (g0['text'] + ' EDITED', g0['text'] + ' EDITED', g0['text'] + ' EDITED twice', g0['text'] + ' EDITED thrice'):
    st = post(f'/api/edit/{sid}', json.dumps({'segment': g0['id'], 'text': t}).encode())
assert seg_of(st, g0['id'])['text'].endswith('thrice')

# merge segments 1 and 2 into one user-owned segment
assert len(segs) >= 3, 'need 3 phrases for the merge test'
g1, g2 = segs[1], segs[2]
st = post(f'/api/merge/{sid}', json.dumps({'segments': [g1['id'], g2['id']], 'text': 'merged by the test'}).encode())
m = seg_of(st, g1['id'])
assert m['merged'] and m['edited'] and m['text'] == 'merged by the test' and m['start'] == g1['start'] and m['end'] == g2['end']
assert all(g['id'] != g2['id'] for g in st['segments']) and len(st['segments']) == len(segs) - 1

# typed text without audio: create, replace, remove
post(f'/api/typed/{sid}', json.dumps({'after_segment': None, 'text': 'typed at start'}).encode())
post(f'/api/typed/{sid}', json.dumps({'after_segment': g0['id'], 'text': 'first note'}).encode())
st = post(f'/api/typed/{sid}', json.dumps({'after_segment': g0['id'], 'text': 'replaced note'}).encode())
assert st['typed'] == [{'after_segment': None, 'text': 'typed at start'}, {'after_segment': g0['id'], 'text': 'replaced note'}], st['typed']
st = post(f'/api/typed/{sid}', json.dumps({'after_segment': None, 'text': ''}).encode())
assert st['typed'] == [{'after_segment': g0['id'], 'text': 'replaced note'}]
h2 = get('/api/health'); assert h2.get('merge') and h2.get('typed')

# save, check the files, delete this test session again
saved = Path(post(f'/api/save/{sid}', json.dumps({'verified': False}).encode())['saved'])
try:
    meta = json.loads((saved / 'session.json').read_text())
    assert (saved / 'audio.wav').is_file() and sf.info(saved / 'audio.wav').frames == len(a), 'audio.wav missing or wrong length'
    assert meta['session'] == sid and len(meta['segments']) == len(segs) - 1
    s0 = meta['segments'][0]
    assert s0['status'] == 'corrected' and len(s0['edits']) == 1, s0['edits']        # 5 edit calls -> 1 entry
    assert s0['edits'][0]['before'] == g0['text'] and s0['edits'][0]['after'].endswith('thrice')
    ms = next(g for g in meta['segments'] if g['id'] == g1['id'])
    rec = ms['edits'][-1]
    assert ms['merged'] and rec['kind'] == 'merge' and [x['id'] for x in rec['segments']] == [g1['id'], g2['id']]
    assert [x['model_text'] for x in rec['segments']] == [g1['model_text'], g2['model_text']]
    assert all('unc' in x and 'check' in x for x in rec['segments'])
    assert meta['typed'] == [dict(meta['typed'][0], after_segment=g0['id'], text='replaced note', label=False)]
    if h['check_model']:
        assert all(g.get('check') for g in meta['segments'] if not g.get('merged')), 'check missing in session.json'
        assert all(x['check'] for x in rec['segments']), 'merge record lost the checks'
finally:
    assert saved.name == sid and saved.parent.name == 'dictation', saved
    shutil.rmtree(saved); print('deleted test session', saved)

if A.json: Path(A.json).write_text(json.dumps(res, indent=1))
assert text.strip(), 'empty transcript'
assert wer <= A.max_wer, f'WER vs offline {wer:.3f} > {A.max_wer}'
assert lag['median'] <= 1.5 and lag['p90'] <= 3.0, f'lag too high: {lag}'
assert final_after_stop <= 5, f'final text {final_after_stop:.1f}s after stop'
if h['check_model']:
    missing = [g['id'] for g in segs if g['final'] and not g.get('check')]
    assert not missing, f'segments without check: {missing}'
    assert all(set(g['check']) >= {'model', 'text', 'disagree'} for g in segs)
print('\nPASS')
