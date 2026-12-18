"""Score models on the read-aloud ground truth (groundtruth/data, status ok, latest take per prompt).
Usage: uv run --extra experiments experiments/cohere/eval_gt.py [models...]  -> gt_hyps.jsonl (cached) and a table."""
import json, sys, re, collections
from pathlib import Path
import jiwer
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
import run_models

import os
GT = Path(os.environ.get('SECOND_LISTEN_DATA', '~/data/second-listen')).expanduser() / 'read-aloud'
OUT = run_models.EXP / 'cohere/gt_hyps.jsonl'
norm_ = EnglishTextNormalizer({})
FILL = re.compile(r'\b(um+|uh+|erm|hmm)\b')
def norm(t): return norm_(FILL.sub(' ', t.replace('–', ' ').replace('—', ' '))) or '_'

latest = {}
for r in map(json.loads, open(GT / 'manifest.jsonl')):
    latest[r['prompt_id']] = r
items = [r for r in latest.values() if r['status'] == 'ok']
cache = {(h['model'], h['audio']): h for h in map(json.loads, open(OUT))} if OUT.exists() else {}
models = sys.argv[1:] or ['parakeet', 'cohere-nano', 'cohere-2b']
with open(OUT, 'a') as f:
    for m in models:
        todo = [r for r in items if (m, r['audio']) not in cache]
        if not todo: continue
        fn = run_models.load(m)
        for r in todo:
            h = dict(model=m, audio=r['audio'], prompt_id=r['prompt_id'], text=fn(str(GT / r['audio'])))
            cache[(m, r['audio'])] = h; print(json.dumps(h, ensure_ascii=False), file=f, flush=True)
refs = [norm(r['text']) for r in items]
print(f"{len(items)} takes, {sum(r['duration'] for r in items)/60:.1f} min, {sum(len(x.split()) for x in refs)} words")
by_cat = collections.defaultdict(list)
for k, r in enumerate(items): by_cat[r['category']].append(k)
print(f"{'model':14}{'WER':>7}{'sub':>5}{'del':>5}{'ins':>5}{'sent err':>9}  " + ' '.join(f'{c[:8]:>8}' for c in sorted(by_cat)))
for m in models:
    hyps = [norm(cache[(m, r['audio'])]['text']) for r in items]
    o = jiwer.process_words(refs, hyps)
    sent = sum(a != b for a, b in zip(refs, hyps)) / len(refs)
    cats = ' '.join(f"{jiwer.wer([refs[k] for k in ks],[hyps[k] for k in ks]):8.1%}" for c, ks in sorted(by_cat.items()))
    print(f"{m:14}{o.wer:7.2%}{o.substitutions:5}{o.deletions:5}{o.insertions:5}{sent:9.0%}  {cats}")
if '-v' in sys.argv or True:
    print('\nerrors by sentence (normalized):')
    for k, r in enumerate(items):
        hs = {m: norm(cache[(m, r['audio'])]['text']) for m in models}
        if any(h != refs[k] for h in hs.values()):
            print(f"\n{r['prompt_id']} REF  {refs[k]}")
            for m, h in hs.items():
                if h != refs[k]: print(f"     {m[:11]:11} {h}")
