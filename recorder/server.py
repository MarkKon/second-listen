"""Read-aloud recorder: show a prompt, record it, save 16 kHz wav + manifest line.

Run:  uv run recorder/server.py   → http://127.0.0.1:8765
Data: data/audio/<prompt>-<time>.wav and data/manifest.jsonl (append-only; latest line per prompt wins).
"""
import base64, io, json, uuid, datetime, random
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import soundfile as sf

HERE = Path(__file__).parent
import os
DATA = Path(os.environ.get('SECOND_LISTEN_DATA', '~/data/second-listen')).expanduser() / 'read-aloud'; AUDIO = DATA / 'audio'; AUDIO.mkdir(parents=True, exist_ok=True)
MANIFEST = DATA / 'manifest.jsonl'
PROMPTS = [json.loads(l) for l in open(HERE / 'prompts.jsonl')]

# interleave categories so consecutive prompts vary
_cats = {}
for p in PROMPTS: _cats.setdefault(p['category'], []).append(p)
ORDER = [p for i in range(max(map(len, _cats.values()))) for c in sorted(_cats) for p in _cats[c][i:i + 1]]


def latest():
    out = {}
    if MANIFEST.exists():
        for l in open(MANIFEST):
            r = json.loads(l); out[r['prompt_id']] = r
    return out


def state():
    done = {k: v for k, v in latest().items() if v['status'] == 'ok'}
    return dict(prompts=ORDER, done=sorted(done), seconds=sum(r['duration'] for r in done.values()))


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, body, ctype='application/json', code=200):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code); self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path == '/': return self.send((HERE / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        if self.path == '/api/state': return self.send(state())
        if self.path == '/favicon.ico': return self.send(b'', 'image/x-icon', 204)
        self.send({'error': 'not found'}, code=404)

    def do_POST(self):
        if self.path != '/api/save': return self.send({'error': 'not found'}, code=404)
        try:
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            prompt = next(p for p in PROMPTS if p['id'] == body['prompt_id'])
            a, sr = sf.read(io.BytesIO(base64.b64decode(body['wav'])), dtype='int16')
            if sr != 16000 or a.ndim != 1: raise ValueError(f'expected 16 kHz mono, got {sr} Hz {a.shape}')
            if len(a) < 0.3 * sr: raise ValueError('recording shorter than 0.3 s')
            limit = 5 + 1.2 * len(body['text'].split())
            if len(a) / sr > limit:
                raise ValueError(f'{len(a)/sr:.0f} s is far too long for this sentence (limit {limit:.0f} s); please re-record')
            ts = datetime.datetime.now().astimezone()
            name = f"{prompt['id']}-{ts:%Y%m%d-%H%M%S}.wav"
            sf.write(AUDIO / name, a, sr, subtype='PCM_16')
            rec = dict(uuid=str(uuid.uuid4()), created_at=ts.isoformat(timespec='seconds'), prompt_id=prompt['id'],
                       category=prompt['category'], prompt_text=prompt['text'], text=body['text'].strip(),
                       edited=body['text'].strip() != prompt['text'], audio=f'audio/{name}',
                       duration=round(len(a) / sr, 3), status='ok', split='eval')
            with open(MANIFEST, 'a') as f: f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            self.send(state())
        except Exception as e:
            self.send({'error': str(e)}, code=400)


if __name__ == '__main__':
    print('Recorder on http://127.0.0.1:8765  (Ctrl-C to stop)')
    ThreadingHTTPServer(('127.0.0.1', 8765), H).serve_forever()
