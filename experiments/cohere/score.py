"""Run from ~/data/second-listen/experiments/cohere (reads hyps.jsonl and wav/ there).
Score hyps.jsonl. LibriSpeech: WER vs reference. Personal: WER vs TypeWhisper's Parakeet
(= disagreement, NOT accuracy) and pairwise disagreement between models. Fillers removed."""
import json, re, sys, collections, itertools
import jiwer

FILL = {'um', 'uh', 'erm', 'hmm', 'mm', 'ah', 'eh', 'mhm', 'uhm'}
NUM = {'0': 'zero', '1': 'one', '2': 'two', '3': 'three', '4': 'four', '5': 'five', '6': 'six', '7': 'seven', '8': 'eight', '9': 'nine'}

def norm(t):
    t = t.lower().replace('’', "'").replace("'", '').replace('-', ' ')
    w = re.findall(r'[a-z0-9]+', t)
    w = [NUM.get(x, x) for x in w if x not in FILL]
    return ' '.join(w) or '_'

rows = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else 'hyps.jsonl')]
by = collections.defaultdict(dict)
for r in rows: by[r['model']][r['id']] = r
models = [m for m in ['parakeet', 'cohere-nano', 'cohere-2b', 'moonshine-tiny', 'moonshine-small', 'moonshine-medium'] if m in by]
print(f"{'model':18}{'Libri WER':>10}{'vs TW-Parakeet':>16}{'RTF personal':>14}{'s/clip':>8}  n")
for m in models:
    R = by[m]
    read = [r for r in R.values() if r['kind'] == 'read']
    pers = [r for r in R.values() if r['kind'] == 'personal']
    lw = jiwer.wer([norm(r['reference']) for r in read], [norm(r['text']) for r in read]) if read else float('nan')
    pw = jiwer.wer([norm(r['parakeet_typewhisper']) for r in pers], [norm(r['text']) for r in pers]) if pers else float('nan')
    rtf = sum(r['seconds'] for r in pers) / max(1e-9, sum(r['audio_seconds'] for r in pers))
    print(f"{m:18}{lw:10.2%}{pw:16.2%}{rtf:14.3f}{sum(r['seconds'] for r in pers)/max(1,len(pers)):8.2f}  {len(read)}/{len(pers)}")

ids = sorted(set.intersection(*[{i for i, r in by[m].items() if r['kind'] == 'personal'} for m in models]))
print('\npairwise word disagreement on', len(ids), 'personal clips (symmetric-ish: WER of column vs row)')
print(' ' * 18 + ''.join(f'{m[:10]:>11}' for m in models))
for a in models:
    print(f'{a:18}' + ''.join(f"{jiwer.wer([norm(by[a][i]['text']) for i in ids],[norm(by[b][i]['text']) for i in ids]):11.2%}" for b in models))
