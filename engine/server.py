"""Local dictation engine: Cohere Transcribe 2 Nano, pseudo-streaming, with a 2B second opinion.

Run:  uv run engine/server.py [--port 8766] [--no-check] [--no-join]
API and data format: README.md next to this file.

Clients POST 16 kHz int16 audio every ~250 ms. The Nano worker cuts the stream into phrases at pauses
(energy VAD); the open phrase is re-transcribed ~3x/s, and once more when it settles. When a phrase
settles, the punctuation at its boundary with the previous phrase is decided with ~3 s of preceding
audio as context (fixes "based on my. Voice so that"), and the 2B model transcribes the phrase in a
separate low-priority worker (`check`). Both workers share the GPU through an arbiter that always lets
Nano go first: the 2B model yields between encoder layers and decoder steps whenever Nano is waiting.
"""
import gc
import argparse, datetime, difflib, io, json, logging, queue, re, resource, sys, threading, time, traceback, uuid
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')        # local engine: never call the Hub at startup
import mlx.core as mx, numpy as np, psutil, soundfile as sf

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
from mlx_asr import MlxAsr as Asr
DATA_ROOT = Path(os.environ.get('SECOND_LISTEN_DATA', '~/data/second-listen')).expanduser()   # private data, never in git
VERSIONS = DATA_ROOT / 'models'
OUT = DATA_ROOT / 'dictation'
TEST_AUDIO = DATA_ROOT / 'test'                 # local test audio for the page's test hook only

SR, FRAME = 16000, 480                          # 30 ms VAD frames
PAUSE_S, MIN_SEG_S, MAX_SEG_S, REDECODE_S = 0.8, 0.8, 20.0, 0.15
IDLE_CACHE_CLEAR_S = 5.0                        # release MLX scratch buffer pool after idle (weights stay resident)
CTX_S, JOIN_MAX_PAUSE_S = 3.0, 2.0              # --no-context only: context for the boundary decision; longer pauses stay breaks
PAD_BEFORE_S, PAD_AFTER_S, GAP_S = 0.3, 0.25, 0.3  # speech-only context: margins around voiced parts, silence between phrases
MAX_CLIP_S = 34.0                               # Nano's feature extractor splits audio over 35 s into chunks
MAX_NEW_TOKENS = 512                            # ~20 s phrase + 3 s context is ~150 tokens; 4096 positions available
EDIT_COALESCE_S = 5.0                           # edits of one segment closer than this are one history entry
IDLE_EVICT_S, MAX_SESSIONS, MAX_SESSION_S = 3600, 16, 3 * 3600
NANO_ID = 'CohereLabs/cohere-transcribe-2.0-nano'
CHECK_ID = 'CohereLabs/cohere-transcribe-2.0'

log = logging.getLogger('engine')
ARGS = None


# ---------------------------------------------------------------- GPU arbiter
class Gpu:
    """One model call on the GPU at a time; Nano always first. The low-priority model calls `yield_()`
    before each encoder layer and after each decoder step, and gives the GPU away while Nano waits, so
    Nano waits at most one layer or step (a few ms)."""
    def __init__(self):
        self.cv = threading.Condition()
        self.busy = False
        self.nano_waiting = 0
        self.nano_wait_ms = []                  # how long Nano waited for the GPU (last 200)
        self.yielded_s = 0.0                    # total time the low-priority holder spent handing the GPU to Nano

    def nano(self): return _Hold(self, True)
    def low(self): return _Hold(self, False)

    def acquire(self, high):
        t = time.perf_counter()
        with self.cv:
            if high: self.nano_waiting += 1
            try:
                self.cv.wait_for(lambda: not self.busy and (high or self.nano_waiting == 0))
            finally:
                if high: self.nano_waiting -= 1
            self.busy = True
        if high: self.nano_wait_ms = self.nano_wait_ms[-199:] + [1000 * (time.perf_counter() - t)]

    def release(self):
        with self.cv:
            self.busy = False; self.cv.notify_all()

    def yield_(self):
        if self.nano_waiting:                   # caller already evaluated its shallow MLX chunk before yielding
            t = time.perf_counter(); self.release(); self.acquire(False); self.yielded_s += time.perf_counter() - t


class _Hold:
    def __init__(self, g, high): self.g, self.high = g, high
    def __enter__(self): self.g.acquire(self.high)
    def __exit__(self, *a): self.g.release()


GPU = Gpu()
WORK_EVENT = threading.Event()


# ---------------------------------------------------------------- models
class Models:
    def __init__(self):
        self.nano = self.check = None
        self.ready = threading.Event()          # Nano loaded and warmed up
        self.check_ready = threading.Event()
        self.loaded = threading.Event()
        self.error = None

    @staticmethod
    def warmed(bits, check=False, version='base'):
        options = dict(yield_fn=GPU.yield_, should_yield=lambda: GPU.nano_waiting > 0) if check else {}
        source = CHECK_ID if check else NANO_ID
        if not check and version != 'base':
            source = version_path(version)
        model = Asr(source, bits=None if bits == 16 else bits,
                    quantize_embed=bits != 16, **options)
        dummy = (np.random.default_rng(0).standard_normal(SR) * 1e-3).astype(np.float32)
        with GPU.low() if check else GPU.nano():
            model.transcribe(dummy, scores=not check, times=True)
            mx.clear_cache()
        return model

    def load(self):
        with CONFIG_LOCK:
            try:
                mx.set_cache_limit(ARGS.cache_limit_mb * 2**20)
                try:
                    self.nano = self.warmed(ARGS.nano_bits, version=ARGS.version)
                except Exception:
                    if ARGS.version == 'base':
                        raise
                    log.exception('Could not load %s, restoring original Nano', ARGS.version)
                    ARGS.version = 'base'
                    self.nano = self.warmed(ARGS.nano_bits)
                self.ready.set()
                log.info('Nano ready (%s-bit MLX)', ARGS.nano_bits)
                if ARGS.check:
                    self.check = self.warmed(ARGS.check_bits, check=True)
                    self.check_ready.set()
                    log.info('2B ready (%s-bit MLX)', ARGS.check_bits)
            except Exception as e:
                self.error = repr(e)
                log.exception('model load failed')
            finally:
                # A failed optional model must not strand queued checks.
                self.loaded.set()

    def configure(self, changes):
        global ARGS
        with CONFIG_LOCK:
            if not self.ready.is_set():
                raise Conflict('Nano is still starting')
            new = validated(ARGS, changes)
            nano_changed = (new.nano_bits, new.version) != (ARGS.nano_bits, ARGS.version)
            check_changed = new.check and (self.check is None or new.check_bits != ARGS.check_bits)
            disabling = not new.check and self.check is not None
            if nano_changed:
                with SESSIONS_LOCK:
                    require_idle()
            # Warm replacements before publishing anything. Live Nano keeps running
            # while the optional model loads. A new take may start during warm-up.
            nano = self.warmed(new.nano_bits, version=new.version) if nano_changed else self.nano
            check = self.warmed(new.check_bits, check=True) if check_changed else self.check
            with SESSIONS_LOCK:
                if nano_changed:
                    require_idle()
                mx.set_cache_limit(new.cache_limit_mb * 2**20)
                self.nano = nano
                self.check = check if new.check else None
                if self.check is None:
                    self.check_ready.clear()
                else:
                    self.check_ready.set()
                self.error = None
                ARGS = new
            if nano_changed or check_changed or disabling:
                del check
                gc.collect()
                mx.clear_cache()
            return configuration()


CONFIG_LOCK = threading.Lock()
RANGES = {'context_s': (0, 34), 'redecode_ms': (50, 1000), 'cache_limit_mb': (0, 4096)}
FLAGS = ('check', 'revise', 'join')
BITS = ('nano_bits', 'check_bits')


def version_path(name):
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', name):
        raise ValueError('invalid Nano version')
    path = VERSIONS / name
    if not path.is_dir() or path.resolve().parent != VERSIONS.resolve():
        raise ValueError('missing Nano version')
    return path


def configuration():
    args = ARGS
    return {k: getattr(args, k) for k in (*RANGES, *FLAGS, *BITS, 'version')}


def validated(args, changes):
    if not isinstance(changes, dict):
        raise ValueError('expected a JSON object')
    for k, v in changes.items():
        if k == 'version':
            if v != 'base':
                version_path(v)
            valid = True
        elif k in FLAGS:
            valid = type(v) is bool
        elif k in BITS:
            valid = type(v) is int and v in (4, 6, 8, 16)
        elif k in RANGES:
            lo, hi = RANGES[k]
            valid = (type(v) is int or (k == 'context_s' and type(v) is float)) and lo <= v <= hi
        else:
            raise ValueError(f'unknown setting: {k}')
        if not valid:
            raise ValueError(f'invalid value for {k}')
    return argparse.Namespace(**(vars(args) | changes))


def require_idle():
    if any(not s.finished() for s in SESSIONS.values()):
        raise Conflict('Waiting for dictation to finish')


MODELS = Models()


def gpu_mem():
    try:
        return dict(backend='mlx',
                    mlx_active_mb=round(mx.get_active_memory() / 2**20),
                    mlx_cache_mb=round(mx.get_cache_memory() / 2**20),
                    mlx_peak_mb=round(mx.get_peak_memory() / 2**20),
                    rss_mb=round(psutil.Process().memory_info().rss / 2**20),
                    peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20))
    except Exception:
        return None


# ---------------------------------------------------------------- text helpers
def norm(w: str) -> str: return re.sub(r'[^0-9a-z]', '', w.lower())


def disagreements(nano_text: str, other_text: str) -> list[int]:
    """Indices into nano_text.split() of words the other transcript doesn't support: substitutions,
    deletions, and the words on either side of an insertion. Case, punctuation and word splitting
    ("fine-tuning" vs "fine tuning" vs "finetuning") don't count."""
    a, owner = [], []                                            # hyphen parts of Nano's words, and their word
    for i, w in enumerate(nano_text.split()):
        for part in re.split(r'[-\u2010-\u2014/]', w):
            if norm(part): a.append(norm(part)); owner.append(i)
    b = [n for w in other_text.split() for n in map(norm, re.split(r'[-\u2010-\u2014/]', w)) if n]
    bad = set()
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == 'equal': continue
        if op == 'replace' and ''.join(a[i1:i2]) == ''.join(b[j1:j2]): continue
        if op in ('replace', 'delete'): bad.update(range(i1, i2))
        else: bad.update(k for k in (i1 - 1, i1) if 0 <= k < len(a))   # insert: neighbours
    return sorted({owner[k] for k in bad})


def join_boundary(prev: str, cur: str, ctx: str):
    """Decide the punctuation between two phrases from a transcript `ctx` of audio that spans the cut.
    Returns (prev, cur) with at most the trailing '.' of prev replaced and the first letter of cur
    lowercased; words are never changed. None if nothing to change or no confident alignment."""
    P, Q, C = prev.split(), cur.split(), ctx.split()
    if not P or not Q or not C or re.search(r'[?!]["\')\]]*$', prev) or not norm(P[-1]) or not norm(Q[0]): return None
    a = [norm(w) for w in P + Q]; c = [norm(w) for w in C]
    m = {}
    for i, j, n in difflib.SequenceMatcher(None, a, c, autojunk=False).get_matching_blocks():
        for k in range(n): m[i + k] = j + k
    k = m.get(len(P) - 1)
    if k is None or m.get(len(P)) != k + 1: return None          # the two words must be adjacent in ctx too
    cw, nw = C[k], C[k + 1]
    if re.search(r'[.?!]["\')\]]*$', cw): return None            # context agrees: real sentence break
    tail = re.search(r'[^0-9A-Za-z]*$', cw).group()              # e.g. ',' or ''
    last = re.sub(r'\.$', '', P[-1]) + tail
    first = Q[0]
    i = next((i for i, ch in enumerate(first) if ch.isalpha()), None)
    j = next((i for i, ch in enumerate(nw) if ch.isalpha()), None)
    if i is not None and j is not None and nw[j].islower() and first[i].isupper() and first != 'I' and not first.startswith("I'"):
        first = first[:i] + first[i].lower() + first[i + 1:]
    if not prev.endswith('.'): last = P[-1]                     # only ever replace a '.' Nano put at the cut
    new_prev, new_cur = ' '.join(P[:-1] + [last]), ' '.join([first] + Q[1:])
    if new_prev == prev and new_cur == cur: return None
    assert [norm(w) for w in new_prev.split() + new_cur.split()] == a
    return new_prev, new_cur


def owned(s):
    """User-owned: edited or merged. The engine never changes such a segment again."""
    return bool(s['edits']) or bool(s.get('merged'))


class Conflict(Exception): pass


FILLER = re.compile(r'^(um+|uh+|erm|hmm+|mm+)$')


def keep_fillers(text: str, unc, alone: str, lower=True):
    """The context pass sometimes drops a filler ("uh", "um") that the phrase decoded alone has, mostly
    right at a cut. Put such fillers back where `alone` has them; nothing else of `alone` is used.
    lower: write a filler that lands at the start in lower case (no sentence break before it)."""
    T, Aw = text.split(), alone.split()
    t = [norm(w) for w in T]; a = [norm(w) for w in Aw]
    out, ou, changed = [], [], False
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, t, a, autojunk=False).get_opcodes():
        if op in ('insert', 'replace'):
            ins = [Aw[j] for j in range(j1, j2) if FILLER.match(a[j]) and a[j] not in t[i1:i2]]
            for w in ins:
                if not out and lower: w = w[0].lower() + w[1:]
                if not out and not lower and T: w = w[0].upper() + w[1:]
                out.append(w); ou.append(0.0); changed = True
        out += T[i1:i2]; ou += (unc[i1:i2] if unc is not None else [])
    if not changed: return text, unc
    if T and out[0] != T[0] and not lower and T[0][:1].isupper() and T[0] != 'I' and not T[0].startswith("I'"):
        k = out.index(T[0]) if T[0] in out else None             # "Uh, So" -> "Uh, so"
        if k == len([w for w in out[:k] if FILLER.match(norm(w))]) and k: out[k] = T[0][0].lower() + T[0][1:]
    return ' '.join(out), (ou if unc is not None else None)


# ---------------------------------------------------------------- audio buffer
class AudioBuf:
    """Append-only float32 buffer with amortised O(1) appends; `view()` is a no-copy snapshot."""
    def __init__(self): self.a = np.zeros(SR * 30, np.float32); self.n = 0
    def append(self, x):
        if self.n + len(x) > len(self.a):
            b = np.zeros(max(2 * len(self.a), self.n + len(x)), np.float32); b[:self.n] = self.a[:self.n]; self.a = b
        self.a[self.n:self.n + len(x)] = x; self.n += len(x)
    def view(self): return self.a[:self.n]
    def __len__(self): return self.n


# ---------------------------------------------------------------- sessions
SEG_KEYS = ('id', 'start', 'end', 'text', 'model_text', 'final', 'unc')


class Session:
    def __init__(self):
        self.id = datetime.datetime.now().strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:4]
        self.created = self.touched = time.time()
        self.audio = AudioBuf()
        self.segments = []            # dicts: id, start, end, text, model_text, final, unc, edits, check, rev, _voice
        self.next_id = 0
        self.seg_start = 0            # sample where the open segment starts
        self.noise = None             # running noise-floor estimate (dB)
        self.last_voice = None        # sample of last voiced frame in open segment
        self.first_voice = None       # sample of first voiced frame in open segment
        self.vad_pos = 0
        self.last_decode_len = 0
        self.live = None              # (start, end, text, unc) of the last live pass over the open phrase
        self.live_tokens = None       # token ids of last live pass, for exact prefix verification
        self.stopped = False
        self.saved = None
        self.decode_ms = []
        self.final_ms = []            # time to decode a settling phrase (with its context)
        self.checks_pending = 0
        self.used_check = False
        self.version = ARGS.version
        self.nano_bits = ARGS.nano_bits
        self.joins = 0
        self.typed = {}               # after_segment id (None: at the start) -> {after_segment, text, at}
        self.edit_t = {}              # segment id -> time of its last edit (for coalescing)
        self.finalizing = False
        self.stepping = False
        self.lock = threading.RLock()

    # ---- HTTP threads
    def add(self, pcm: np.ndarray):
        with self.lock:
            self.touched = time.time()
            if len(self.audio) / SR > MAX_SESSION_S: raise ValueError('session too long')
            self.audio.append(pcm)
        WORK_EVENT.set()

    def finished(self):
        with self.lock:
            return (self.stopped and not self.stepping and not self.finalizing
                    and (self.last_voice is None or self.last_voice <= self.seg_start)
                    and all(s['final'] for s in self.segments)
                    and self.vad_pos + FRAME > len(self.audio))


    def state(self):
        with self.lock:
            return dict(id=self.id, seconds=len(self.audio) / SR, stopped=self.stopped, done=self.finished(),
                        segments=[{k: s[k] for k in SEG_KEYS} | {'edited': owned(s), 'check': s['check'], 'rev': s['rev'],
                                                                  'merged': bool(s.get('merged'))}
                                  for s in self.segments],
                        typed=[{k: t[k] for k in ('after_segment', 'text')} for t in self.typed_list()],
                        decode_ms=round(float(np.median(self.decode_ms[-20:])), 1) if self.decode_ms else None,
                        final_decode_ms=round(float(np.median(self.final_ms[-20:])), 1) if self.final_ms else None,
                        checks_pending=self.checks_pending, ready=MODELS.ready.is_set(),
                        processed=self.vad_pos / SR, finalizing=self.finalizing)

    def _settled(self, seg_id):
        s = next((s for s in self.segments if s['id'] == seg_id), None)
        if s is None: raise KeyError(f'no segment {seg_id}')
        if not s['final']: raise Conflict(f'segment {seg_id} is not settled yet')
        return s

    def _now(self): return datetime.datetime.now().astimezone().isoformat(timespec='seconds')

    def edit(self, seg_id, text):
        """Idempotent: the same text again adds nothing. Edits of one segment that follow each other
        within EDIT_COALESCE_S are one history entry (first `before`, latest `after`)."""
        with self.lock:
            self.touched = time.time()
            s = self._settled(seg_id)
            if text == s['text']: return
            last = s['edits'][-1] if s['edits'] else None
            now = time.time()
            if last and last.get('kind', 'edit') == 'edit' and now - self.edit_t.get(seg_id, 0) < EDIT_COALESCE_S:
                last['after'] = text; last['last_at'] = self._now(); last['n'] = last.get('n', 1) + 1
                if last['after'] == last['before']: s['edits'].pop()          # typed back to the start: no edit
            else:
                s['edits'].append(dict(kind='edit', at=self._now(), recording_second=round(len(self.audio) / SR, 2),
                                       before=s['text'], after=text))
            self.edit_t[seg_id] = now
            s.setdefault('model_unc', s['unc'])
            s['text'] = text; s['unc'] = None      # scores belong to the model's text, not the fix; check refers to model_text

    def merge(self, ids, text):
        """Replace contiguous settled segments by one user-owned segment with the user's text. It keeps the
        first id; a merge record in its edits keeps everything the originals had."""
        with self.lock:
            self.touched = time.time()
            if not ids: raise ValueError('segments: give at least one id')
            segs = [self._settled(i) for i in ids]
            pos = [self.segments.index(g) for g in segs]
            if pos != list(range(pos[0], pos[0] + len(pos))): raise ValueError('segments must be contiguous and in order')
            keep = ('id', 'start', 'end', 'text', 'model_text', 'unc', 'model_unc', 'check', 'rev', 'edits')
            rec = dict(kind='merge', at=self._now(), recording_second=round(len(self.audio) / SR, 2),
                       segments=[{k: g.get(k) for k in keep} for g in segs], before=' '.join(g['text'] for g in segs), after=text)
            first = segs[0]
            merged = dict(id=first['id'], start=first['start'], end=segs[-1]['end'], text=text,
                          model_text=' '.join(g['model_text'] for g in segs if g['model_text']), final=True, unc=None,
                          edits=[e for g in segs for e in g['edits']] + [rec], check=None, rev=0, merged=True,
                          _voice=(first.get('_voice', (None, None))[0], segs[-1].get('_voice', (None, None))[1]),
                          _spans=[sp for g in segs for sp in (g.get('_spans') or [])])
            self.segments[pos[0]:pos[-1] + 1] = [merged]
            gone = set(ids[1:])
            for g in gone:                                        # typed notes after a merged-away segment move after the merge
                if g in self.typed:
                    t = self.typed.pop(g); old = self.typed.get(first['id'])
                    self.typed[first['id']] = dict(t, text=(old['text'] + ' ' + t['text']) if old else t['text'])
            self.edit_t.pop(first['id'], None)

    def type_text(self, after, text):
        """Text the user typed that has no audio, after segment `after` (None: before the first). Replaces
        the note at that position; empty text removes it."""
        with self.lock:
            self.touched = time.time()
            if after is not None and not any(s['id'] == after for s in self.segments): raise KeyError(f'no segment {after}')
            if not text: self.typed.pop(after, None)
            else: self.typed[after] = dict(after_segment=after, text=text, at=self._now())

    def typed_list(self):
        order = {None: -1} | {s['id']: k for k, s in enumerate(self.segments)}
        return sorted(self.typed.values(), key=lambda t: order.get(t['after_segment'], 1e9))

    def segment_wav(self, seg_id, word=None):
        with self.lock:
            g = next((x for x in self.segments if x['id'] == seg_id), None)
            if g is None: raise KeyError(f'no segment {seg_id}')
            a = self.audio.view()[int(g['start'] * SR):int(g['end'] * SR)].copy()
            text = g['text']
        if word is not None and 0 <= word < len(text.split()) and len(a) <= 35 * SR:
            # Align only on demand. A revised phrase may differ from standalone decoding.
            decoded, _, times = self._nano(a, scores=False, times=True)
            match = next((j + word - i for i, j, n in difflib.SequenceMatcher(
                None, text.split(), decoded.split(), autojunk=False).get_matching_blocks()
                if i <= word < i + n), None)
            if times and match is not None and times[match]:
                start, end = times[match]
                a = a[max(0, int((start - .12) * SR)):int((end + .12) * SR)]
        b = io.BytesIO(); sf.write(b, a, SR, format='WAV', subtype='PCM_16'); return b.getvalue()

    def save(self, verified):
        d = OUT / self.id; d.mkdir(parents=True, exist_ok=True)
        with self.lock:
            self.touched = time.time()
            audio = self.audio.view().copy()
            segs = [{k: v for k, v in s.items() if not k.startswith('_')} for s in self.segments if s['final']]
            typed = [dict(t, label=False) for t in self.typed_list()]
        sf.write(d / 'audio.wav', (np.clip(audio, -1, 1) * 32767).astype(np.int16), SR, subtype='PCM_16')
        for s in segs: s['status'] = 'gold' if verified else ('corrected' if s['edits'] else 'unreviewed')
        meta = dict(session=self.id, saved_at=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
                    model=NANO_ID, version=self.version, nano_bits=self.nano_bits, check_model=CHECK_ID if self.used_check else None, mode='verbatim', audio='audio.wav',
                    duration=round(len(audio) / SR, 2), verified=verified, split='eval', segments=segs, typed=typed,
                    note='status: gold = user confirmed whole session; corrected = user edited this segment; '
                         'unreviewed = model text only. Segment times are seconds into audio.wav. '
                         'check = second opinion of check_model on the segment audio; check.disagree indexes '
                         'model_text.split(). merged = user joined segments (edits holds a merge record with the '
                         'originals). typed = text the user typed without audio: NOT a training label.')
        tmp = d / 'session.json.tmp'; tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1)); tmp.replace(d / 'session.json')
        self.saved = time.time()
        return str(d)

    # ---- Nano worker thread
    def step(self):
        # VAD may reach the end before the first live decode has published a
        # segment. A concurrent stop must not report done or allow a Nano swap.
        with self.lock:
            if self.finished(): return
            self.stepping = True
            audio = self.audio.view()
        try:
            self._step(audio)
        finally:
            with self.lock: self.stepping = False

    def _step(self, audio):
        while self.vad_pos + FRAME <= len(audio):
            f = audio[self.vad_pos:self.vad_pos + FRAME]
            db = 10 * np.log10(np.mean(f ** 2) + 1e-10)
            self.noise = db if self.noise is None else (min(db, self.noise + 0.05) if db > self.noise else 0.9 * self.noise + 0.1 * db)
            if db > max(self.noise + 12, -60):
                if self.last_voice is None or self.last_voice <= self.seg_start: self.first_voice = self.vad_pos
                self.last_voice = self.vad_pos + FRAME
            self.vad_pos += FRAME
        open_len = len(audio) - self.seg_start
        voiced = self.last_voice is not None and self.last_voice > self.seg_start
        close_at = None
        if voiced and (self.vad_pos - self.last_voice) / SR >= PAUSE_S and (self.last_voice - self.seg_start) / SR >= MIN_SEG_S:
            close_at = self.last_voice + int(0.25 * SR)
        elif open_len / SR >= MAX_SEG_S:  # force a cut at the quietest 100 ms of the last 3 s
            tail = audio[len(audio) - 3 * SR:]
            e = np.convolve(tail ** 2, np.ones(1600), 'valid')
            close_at = len(audio) - 3 * SR + int(np.argmin(e)) + 800
        elif self.stopped and voiced:
            close_at = len(audio)
        if close_at is not None:
            self._finalize(audio, min(close_at, len(audio)))
        elif voiced and (len(audio) - self.last_decode_len) / SR >= ARGS.redecode_ms / 1000:
            self.last_decode_len = len(audio)
            text, unc, toks = self._nano(audio[self.seg_start:], draft_tokens=self.live_tokens, return_tokens=True)
            self.live = (self.seg_start, len(audio), text, unc)
            self.live_tokens = toks
            with self.lock:
                seg = self._open_seg()
                seg.update(start=self.seg_start / SR, end=len(audio) / SR, text=text, model_text=text, unc=unc)
        elif not voiced and self.stopped:
            with self.lock: self.segments = [s for s in self.segments if s['final']]

    def _open_seg(self):
        live = [s for s in self.segments if not s['final']]
        if live: return live[0]
        seg = dict(id=self.next_id, start=self.seg_start / SR, end=self.seg_start / SR, text='', model_text='', final=False,
                   unc=None, edits=[], check=None, rev=0)
        self.next_id += 1; self.segments.append(seg); return seg

    def _finalize(self, audio, end):
        self.finalizing = True                 # `done` waits for the boundary decision too
        try:
            start = self.seg_start
            voice = (self.first_voice, self.last_voice)
            spans = [(max(start, voice[0] - int(PAD_BEFORE_S * SR)) if voice[0] is not None else start,
                      min(end, voice[1] + int(PAD_AFTER_S * SR)) if voice[1] is not None else end)]
            t0 = time.perf_counter()
            ctx = self._context_decode(audio, start, end, voice) if ARGS.context_s > 0 else None
            alone_toks = None
            if ctx is None:
                text, unc, alone_toks = self._nano(audio[start:end], draft_tokens=self.live_tokens, return_tokens=True)
            else:
                text, unc = ctx['text'], ctx['unc']
                lv = self.live                         # the phrase decoded alone: the last live pass, if it heard it all
                if not (lv and lv[0] == start and voice[1] is not None and lv[1] >= min(end, voice[1] + int(0.1 * SR))):
                    t_a, u_a, alone_toks = self._nano(audio[start:end], draft_tokens=self.live_tokens, return_tokens=True)
                    lv = (start, end, t_a, u_a)
                else:
                    alone_toks = self.live_tokens
                text, unc = keep_fillers(text, unc, lv[2], lower=not ctx['sentence_end_before'])
            self.final_ms = self.final_ms[-99:] + [1000 * (time.perf_counter() - t0)]
            with self.lock:
                self.seg_start = end; self.last_decode_len = end; self.last_voice = None; self.first_voice = None
                self.live_tokens = None
                seg = self._open_seg()
                seg.update(start=start / SR, end=end / SR, text=text, model_text=text, unc=unc, final=True, _voice=voice, _spans=spans)
                if not text: self.segments.remove(seg); return
                prev = self.segments[-2] if len(self.segments) >= 2 and self.segments[-2] is not seg else None
                checker = MODELS.check
                if checker is not None or (not MODELS.loaded.is_set() and ARGS.check):
                    self.used_check = True
                    if ctx is None: CHECKS.submit(checker, self, seg['id'], audio[start:end].copy(), draft_tokens=alone_toks)
                    else: CHECKS.submit(checker, self, seg['id'], ctx['audio'], ctx['cut_s'], audio[start:end].copy(), draft_tokens=ctx.get('tokens'))
                if ctx is not None and prev is not None and prev is ctx['prev_seg']: self._revise_prev(prev, ctx)
            if ARGS.join and prev is not None and ctx is None: self._join(audio, prev, seg)
        finally:
            self.finalizing = False

    def _context_decode(self, audio, start, end, voice):
        """Decode the settling phrase after up to `--context-s` s of this session's earlier speech, and keep
        the words the model's word timestamps put after the cut. The context is speech only: each earlier
        phrase is trimmed to its voiced part, and phrases are joined with 0.3 s of silence, so long pauses
        and editing gaps are skipped. None (decode alone) if there is no context or the split isn't clean."""
        with self.lock: prevs = [s for s in self.segments if s['final']]
        if not prevs: return None
        fv = voice[0]
        c0 = max(start, fv - int(PAD_BEFORE_S * SR)) if fv is not None else start
        cur_len = (end - c0) / SR
        budget = min(ARGS.context_s, MAX_CLIP_S - cur_len - 0.5)
        pieces, total = [], 0.0                                  # (segment, a0, a1, partial), oldest first
        spans = [(s, a0, a1) for s in prevs for a0, a1 in s.get('_spans') or [(int(s['start'] * SR), int(s['end'] * SR))]]
        for s, a0, a1 in reversed(spans):                        # merged segments keep their phrases' spans
            if budget - total < 1.0: break
            if a1 - a0 < 0.1 * SR: continue
            partial = (a1 - a0) / SR > budget - total
            if partial:                                          # keep its tail, cut in the quietest 100 ms near the limit
                lo = a1 - int((budget - total) * SR)
                seg_e = audio[lo:min(a1, lo + SR)] ** 2
                if len(seg_e) > 1600: lo += int(np.argmin(np.convolve(seg_e, np.ones(1600), 'valid'))) + 800
                a0 = lo
            pieces.insert(0, (s, a0, a1, partial)); total += (a1 - a0) / SR + GAP_S
            if partial: break
        if not pieces: return None
        gap = np.zeros(int(GAP_S * SR), np.float32)
        parts, offs, o = [], [], 0
        for _, a0, a1, _ in pieces:
            offs.append(o); parts += [audio[a0:a1], gap]; o += a1 - a0 + len(gap)
        cut = o                                                  # the new phrase starts here in the concatenation
        x = np.concatenate(parts + [audio[c0:end]])
        # Build exact-verification draft tokens from the context phrases + last live pass (only when oldest piece isn't partial)
        draft_tokens = None
        if not pieces[0][3]:
            seen_ids, ctx_texts = set(), []
            for ps_i, _, _, _ in pieces:
                if ps_i['id'] not in seen_ids:
                    seen_ids.add(ps_i['id'])
                    if ps_i['model_text']: ctx_texts.append(ps_i['model_text'])
            if self.live and self.live[0] == start and self.live[2]:
                ctx_texts.append(self.live[2])
            if ctx_texts:
                draft_tokens = MODELS.nano.tok.encode(' '.join(ctx_texts), add_special_tokens=False).ids
        text, unc, times, ctx_tokens = self._nano(x, times=True, draft_tokens=draft_tokens, return_tokens=True)
        if times is None:
            log.info('context decode of %s: no word times, decoding the phrase alone', self.id); return None
        words = text.split()
        cut_s, owner, last = (cut - GAP_S * SR / 2) / SR, [], 0
        bounds = [(off - GAP_S * SR / 2) / SR for off in offs[1:]] + [cut_s]   # piece k ends at bounds[k]
        for w, t in zip(words, times):
            if t is not None:
                mid = (t[0] + t[1]) / 2
                last = next((k for k, b in enumerate(bounds) if mid < b), len(pieces))
            owner.append(last)                                   # punctuation-only words go with the word before
        log.debug('context %s: cut %.2fs bounds %s | %s', self.id, cut_s, [round(b, 2) for b in bounds],
                  ' '.join(f'{w}@{t[0]:.2f}-{t[1]:.2f}' if t else w for w, t in zip(words, times)))
        if owner != sorted(owner): log.info('context decode of %s: words out of order, decoding alone', self.id); return None
        new = [i for i, k in enumerate(owner) if k == len(pieces)]
        if not new:
            if voice[0] is not None and voice[1] is not None and (voice[1] - voice[0]) / SR > 0.5:
                log.info('context decode of %s: nothing after the cut, decoding alone', self.id); return None
            return dict(text='', unc=[], prev_seg=None, audio=x, cut_s=cut_s, sentence_end_before=True)
        sl = lambda idx: (' '.join(words[i] for i in idx), [unc[i] for i in idx] if unc is not None else None)
        before = [words[i] for i, k in enumerate(owner) if k < len(pieces)]
        r = dict(audio=x, cut_s=cut_s, prev_seg=None, tokens=ctx_tokens,
                 sentence_end_before=not before or bool(re.search(r'[.?!]["\')\]]*$', before[-1])))
        r['text'], r['unc'] = sl(new)
        ps, _, _, partial = pieces[-1]
        prev_idx = [i for i, k in enumerate(owner) if k == len(pieces) - 1]
        if prev_idx:
            r['prev_seg'], r['prev_partial'] = ps, partial or len(ps.get('_spans') or []) != 1; r['prev_text'], r['prev_unc'] = sl(prev_idx)
        return r

    def _revise_prev(self, prev, ctx):
        """Called under self.lock. The context pass heard the previous phrase with speech on both sides:
        take its words for it (--revise), or at least its punctuation at the cut. Never touches edits."""
        if owned(prev) or not ctx.get('prev_text'): return
        old = prev['model_text']
        if ARGS.revise and not ctx['prev_partial']:
            new, unc = keep_fillers(ctx['prev_text'], ctx['prev_unc'], old, lower=not ctx['prev_text'][:1].isupper())
        else:                                                    # only the last word's trailing punctuation
            P, C = old.split(), ctx['prev_text'].split()
            if not P or not C or norm(P[-1]) != norm(C[-1]): return
            new, unc = ' '.join(P[:-1] + [C[-1]]), prev['unc']
        if new == old: return
        log.info('revise %s/%s: %r -> %r', self.id, prev['id'], old[-60:], new[-60:])
        prev['text'] = prev['model_text'] = new; prev['unc'] = unc; prev['rev'] += 1
        if prev.get('check'): prev['check']['disagree'] = disagreements(new, prev['check']['text'])

    def _join(self, audio, prev, seg):
        """Undo a false sentence break at the cut between prev and seg (see join_boundary)."""
        with self.lock:
            if owned(prev) or prev['end'] != seg['start']: return
            pv, sv = prev.get('_voice', (None, None)), seg['_voice']
            if pv[1] is not None and sv[0] is not None and (sv[0] - pv[1]) / SR > JOIN_MAX_PAUSE_S: return
            p_text, s_text = prev['model_text'], seg['model_text']
        s0, e = int(seg['start'] * SR), int(seg['end'] * SR)
        p0 = int(prev['start'] * SR)
        if (s0 - p0) / SR <= CTX_S + 1: c0 = p0                # short previous phrase: take all of it
        else:                                                  # else cut the context at the quietest 100 ms 2-4 s back
            lo, hi = s0 - int((CTX_S + 1) * SR), s0 - int((CTX_S - 1) * SR)
            en = np.convolve(audio[lo:hi] ** 2, np.ones(1600), 'valid')
            c0 = lo + int(np.argmin(en)) + 800
        ctx, _ = self._nano(audio[c0:e], scores=False)
        r = join_boundary(p_text, s_text, ctx)
        if r is None: return
        with self.lock:                                        # user may have edited meanwhile
            if owned(prev) or owned(seg) or prev['model_text'] != p_text or seg['model_text'] != s_text: return
            log.info('join %s: %r|%r -> %r|%r', self.id, p_text[-25:], s_text[:25], r[0][-25:], r[1][:25])
            prev['text'] = prev['model_text'] = r[0]; prev['rev'] += 1
            seg['text'] = seg['model_text'] = r[1]; seg['rev'] += 1
            self.joins += 1

    def _nano(self, a, scores=True, times=False, draft_tokens=None, return_tokens=False):
        t = time.perf_counter()
        try:
            with GPU.nano():
                return MODELS.nano.transcribe(a, scores=scores, times=times,
                                              draft_tokens=draft_tokens, return_tokens=return_tokens)
        except Exception:
            log.error('Nano failed on %.2f s of audio in %s:\n%s', len(a) / SR, self.id, traceback.format_exc())
            base = ('', None, None) if times else ('', None)
            return base + ([],) if return_tokens else base
        finally:
            self.decode_ms = self.decode_ms[-99:] + [1000 * (time.perf_counter() - t)]


SESSIONS: dict[str, Session] = {}
SESSIONS_LOCK = threading.Lock()


def evict():
    now = time.time()
    with SESSIONS_LOCK:
        for sid, s in list(SESSIONS.items()):
            idle = now - s.touched
            if idle > IDLE_EVICT_S or (s.saved and now - s.created > IDLE_EVICT_S and s.finished()):
                del SESSIONS[sid]; log.info('evicted session %s (idle %.0fs, saved=%s)', sid, idle, bool(s.saved))
        # bound memory: keep at most MAX_SESSIONS, dropping finished ones (oldest activity first), then any
        for pred in (lambda s: s.finished(), lambda s: True):
            for s in sorted(SESSIONS.values(), key=lambda s: s.touched):
                if len(SESSIONS) <= MAX_SESSIONS: break
                if pred(s): del SESSIONS[s.id]; log.info('evicted session %s (too many sessions)', s.id)


def nano_worker():
    MODELS.ready.wait()
    last_evict = 0
    last_busy = time.time()
    cache_cleared = True
    while True:
        busy = False
        try:
            if time.time() - last_evict > 30: evict(); last_evict = time.time()
            with SESSIONS_LOCK: sessions = list(SESSIONS.values())
            for s in sessions:
                if not s.finished():
                    try: s.step()
                    except Exception: log.error('step failed for %s:\n%s', s.id, traceback.format_exc()); time.sleep(0.2)
                    busy = True
            if busy:
                last_busy = time.time()
                cache_cleared = False
            elif not cache_cleared and CHECKS.idle() and time.time() - last_busy >= IDLE_CACHE_CLEAR_S:
                with GPU.low():
                    mx.clear_cache()
                cache_cleared = True
        except Exception:
            log.error('worker loop:\n%s', traceback.format_exc())
        WORK_EVENT.wait(timeout=0.02 if busy else 1.0)
        WORK_EVENT.clear()


# ---------------------------------------------------------------- 2B check worker
class Checks:
    def __init__(self):
        self.q = queue.Queue()
        self.ms = []; self.gpu_ms = []; self.lag_s = []
        self._busy = False

    def idle(self): return not self._busy and self.q.empty()

    def submit(self, checker, s, seg_id, a, cut_s=None, alone=None, draft_tokens=None):
        """a: the phrase audio, or (with cut_s) the context audio whose words after cut_s are the phrase;
        `alone` is then the phrase audio by itself, the fallback if words can't be timed."""
        with s.lock: s.checks_pending += 1
        # Pin the submitted model through completion, even if a swap
        # happens while this job is waiting or yielding to Nano.
        self.q.put((s, seg_id, a, cut_s, alone, draft_tokens, time.time(), checker))

    def run(self):
        MODELS.loaded.wait()
        while True:
            s, seg_id, a, cut_s, alone, draft_tokens, t_sub, model = self.q.get()
            self._busy = True
            try:
                if s.id not in SESSIONS: continue
                if model is None: model = MODELS.check  # queued during startup
                if model is None: continue
                with GPU.low():
                    t, y0 = time.perf_counter(), GPU.yielded_s
                    if cut_s is None:
                        text, _ = model.transcribe(a, scores=False, draft_tokens=draft_tokens)
                    else:
                        text, _, times = model.transcribe(a, scores=False, times=True, draft_tokens=draft_tokens)
                        if times is None: text, _ = model.transcribe(alone, scores=False)
                        else:
                            keep, last = [], False
                            for w, tt in zip(text.split(), times):
                                if tt is not None: last = (tt[0] + tt[1]) / 2 >= cut_s
                                if last: keep.append(w)
                            text = ' '.join(keep)
                    ms = 1000 * (time.perf_counter() - t)             # wall time, including Nano's turns
                    gpu_ms = ms - 1000 * (GPU.yielded_s - y0)          # the 2B's own GPU time
                self.ms = self.ms[-199:] + [ms]; self.gpu_ms = self.gpu_ms[-199:] + [gpu_ms]
                self.lag_s = self.lag_s[-199:] + [time.time() - t_sub]
                with s.lock:
                    seg = next((x for x in s.segments if x['id'] == seg_id), None)
                    if seg is not None and not seg.get('merged'):       # a merge replaced it: the originals are in its record
                        seg['check'] = dict(model=CHECK_ID, bits=model.bits or 16, text=text, disagree=disagreements(seg['model_text'], text),
                                            ms=round(gpu_ms))
            except Exception:
                log.error('check failed for %s/%s:\n%s', s.id, seg_id, traceback.format_exc())
            finally:
                del model
                self._busy = False
                with s.lock: s.checks_pending -= 1


CHECKS = Checks()


def stats():
    q = lambda xs, p: round(float(np.percentile(xs, p)), 1) if xs else None
    return dict(check_gpu_ms_p50=q(CHECKS.gpu_ms, 50), check_gpu_ms_p90=q(CHECKS.gpu_ms, 90),
                check_wall_ms_p50=q(CHECKS.ms, 50), check_wall_ms_p90=q(CHECKS.ms, 90),
                check_lag_s_p50=q(CHECKS.lag_s, 50), check_lag_s_p90=q(CHECKS.lag_s, 90),
                nano_gpu_wait_n=len(GPU.nano_wait_ms),
                nano_gpu_wait_ms_p50=q(GPU.nano_wait_ms, 50), nano_gpu_wait_ms_p99=q(GPU.nano_wait_ms, 99),
                nano_gpu_wait_ms_max=round(max(GPU.nano_wait_ms), 1) if GPU.nano_wait_ms else None,
                sessions=len(SESSIONS), recording=sum(not x.stopped and time.time() - x.touched < 10 for x in list(SESSIONS.values())),
                memory=gpu_mem() if MODELS.ready.is_set() else None)


# ---------------------------------------------------------------- HTTP
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, body, ctype='application/json', code=200):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(b)))
        self.send_header('Cache-Control', 'no-store'); self.end_headers(); self.wfile.write(b)

    def body(self):
        n = int(self.headers.get('Content-Length', 0) or 0)
        if n > 16 * 2**20: raise ValueError('body too large')
        return self.rfile.read(n)

    def session(self, sid):
        s = SESSIONS.get(sid)
        if s is None: raise LookupError(f'unknown session {sid}')
        return s

    def handle_errors(self, fn):
        try: return fn()
        except LookupError as e: return self.send({'error': str(e.args[0]) if e.args else repr(e)}, code=404)
        except Conflict as e: return self.send({'error': str(e)}, code=409)
        except Exception as e: return self.send({'error': repr(e)}, code=400)

    def do_GET(self): self.handle_errors(self._get)
    def do_POST(self): self.handle_errors(self._post)

    def _get(self):
        p = self.path.split('?')[0]
        if p == '/': return self.send((HERE / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        if p == '/favicon.ico': return self.send(b'', 'image/x-icon', 204)
        if p == '/api/health':
            return self.send(dict(ok=True, ready=MODELS.ready.is_set(), backend='mlx',
                                  config=configuration(), model=NANO_ID, nano_bits=ARGS.nano_bits,
                                  check_model=CHECK_ID if ARGS.check else None,
                                  check_bits=ARGS.check_bits if ARGS.check else None,
                                  check_ready=MODELS.check_ready.is_set(), port=ARGS.port, join=ARGS.join,
                                  context_s=ARGS.context_s, revise=ARGS.revise, merge=True, typed=True, error=MODELS.error))
        if p == '/api/config': return self.send(configuration())
        if p == '/api/stats': return self.send(stats())
        if p.startswith('/api/state/'): return self.send(self.session(p.split('/')[3]).state())
        if p.startswith('/api/segment/'):           # /api/segment/<sid>/<seg> -> wav of that segment
            parts = p.split('/')
            if len(parts) not in (5, 6): raise LookupError('use /api/segment/<sid>/<segId>')
            return self.send(self.session(parts[3]).segment_wav(int(parts[4]), int(parts[5]) if len(parts) == 6 else None), 'audio/wav')
        if p.startswith('/test/'):                  # local test audio only
            f = (TEST_AUDIO / p[6:]).resolve()
            if f.parent == TEST_AUDIO.resolve() and f.is_file(): return self.send(f.read_bytes(), 'audio/wav')
        self.send({'error': 'not found'}, code=404)

    def _post(self):
        p = self.path.split('?')[0]
        if p == '/api/config':
            if self.headers.get_content_type() != 'application/json' or self.headers.get('Origin'):
                return self.send({'error': 'use a native JSON client'}, code=403)
            return self.send(MODELS.configure(json.loads(self.body())))
        if p == '/api/start':
            self.body()
            with SESSIONS_LOCK:
                s = Session()
                SESSIONS[s.id] = s
            return self.send(s.state())
        parts = p.split('/')
        if len(parts) < 4 or parts[1] != 'api': return self.send({'error': 'not found'}, code=404)
        s = self.session(parts[3])
        if p.startswith('/api/cancel/'):
            self.body()
            with SESSIONS_LOCK:
                SESSIONS.pop(s.id, None)
            return self.send(dict(cancelled=True))
        if p.startswith('/api/audio/'):
            b = self.body()
            s.add(np.frombuffer(b[:len(b) // 2 * 2], '<i2').astype(np.float32) / 32768); return self.send(s.state())
        if p.startswith('/api/stop/'):
            self.body()
            with s.lock: s.stopped = True; s.touched = time.time()
            WORK_EVENT.set()
            return self.send(s.state())
        if p.startswith('/api/edit/'):
            j = json.loads(self.body()); s.edit(int(j['segment']), str(j['text']).strip()); return self.send(s.state())
        if p.startswith('/api/merge/'):
            j = json.loads(self.body()); s.merge([int(x) for x in j['segments']], str(j['text']).strip()); return self.send(s.state())
        if p.startswith('/api/typed/'):
            j = json.loads(self.body()); a = j.get('after_segment')
            s.type_text(None if a is None else int(a), str(j.get('text', '')).strip()); return self.send(s.state())
        if p.startswith('/api/save/'):
            raw = self.body(); j = json.loads(raw) if raw.strip() else {}
            return self.send(dict(saved=s.save(bool(j.get('verified')))))
        self.send({'error': 'not found'}, code=404)


def main():
    global ARGS, OUT
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--port', type=int, default=8766)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--no-check', dest='check', action='store_false', help='no 2B second opinion (saves ~1.2 GB)')
    ap.add_argument('--version', default='base')
    ap.add_argument('--nano-bits', type=int, default=8, choices=(4, 6, 8, 16), help='Nano quantization bits (default 8; 16 = bf16)')
    ap.add_argument('--check-bits', type=int, default=4, choices=(4, 6, 8, 16), help='2B check quantization bits (default 4; 16 = bf16)')
    ap.add_argument('--cache-limit-mb', type=int, default=128, help='MLX Metal buffer cache limit in MB (default 128)')
    ap.add_argument('--no-join', dest='join', action='store_false', help='keep the sentence break Nano puts at every cut')
    ap.add_argument('--context-s', type=float, default=20.0,
                    help='decode a settling phrase after up to this many seconds of earlier speech (0: alone)')
    ap.add_argument('--no-revise', dest='revise', action='store_false',
                    help="don't replace the previous phrase's words with the context pass's (punctuation only)")
    ap.add_argument('--redecode-ms', type=int, default=round(REDECODE_S * 1000))
    ap.add_argument('--sessions-folder', type=Path, default=OUT)
    ARGS = ap.parse_args()
    OUT = ARGS.sessions_folder.expanduser()
    # Missing or damaged personal weights must not prevent startup. load() validates
    # their path and falls back to the original weights before accepting dictation.
    try: validated(ARGS, configuration() | {'version': 'base'})
    except ValueError as e: ap.error(str(e))
    logging.basicConfig(level=logging.DEBUG if os.environ.get('ENGINE_DEBUG') else logging.INFO, format='%(asctime)s %(levelname)s %(message)s', stream=sys.stderr)
    logging.getLogger('httpx').setLevel(logging.WARNING)
    srv = ThreadingHTTPServer((ARGS.host, ARGS.port), H); srv.daemon_threads = True
    threading.Thread(target=MODELS.load, daemon=True, name='load').start()
    threading.Thread(target=nano_worker, daemon=True, name='nano').start()
    threading.Thread(target=CHECKS.run, daemon=True, name='check').start()
    log.info('Dictation engine on http://%s:%d (mlx, nano=%dbit, check=%s/%dbit, join=%s)',
             ARGS.host, ARGS.port, ARGS.nano_bits, ARGS.check, ARGS.check_bits, ARGS.join)
    srv.serve_forever()


if __name__ == '__main__':
    main()
