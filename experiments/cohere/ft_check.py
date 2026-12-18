"""Run from ~/data/second-listen/experiments/cohere (reads hyps.jsonl and wav/ there).
Feasibility check: can we fine-tune Cohere Transcribe 2 Nano on this Mac (MPS)?"""
import torch, time, json, sys, soundfile as sf
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from peft import LoraConfig, get_peft_model
mid = 'CohereLabs/cohere-transcribe-2.0-nano'
proc = AutoProcessor.from_pretrained(mid)
read = [r for r in map(json.loads, open('hyps.jsonl')) if r['model'] == 'cohere-2b' and r['kind'] == 'read'][:8]
def batch(rows):
    feats, ids, labs = [], [], []
    for r in rows:
        a, _ = sf.read(f"wav/{r['id']}.wav", dtype='float32')
        x = proc.apply_transcription_request(a, language='en')
        prompt = x['decoder_input_ids'][0].tolist()
        tgt = proc.tokenizer(' ' + r['reference'].capitalize(), add_special_tokens=False)['input_ids'] + [3]
        seq = prompt + tgt
        ids.append(seq[:-1]); labs.append([-100] * (len(prompt) - 1) + tgt); feats.append(x)
    L = max(map(len, ids)); T = max(f['input_features'].shape[1] for f in feats)
    pad = lambda s, v: s + [v] * (L - len(s))
    inf = torch.zeros(len(rows), T, 128); am = torch.zeros(len(rows), T, dtype=torch.long)
    for k, f in enumerate(feats):
        n = f['input_features'].shape[1]; inf[k, :n] = f['input_features'][0]; am[k, :n] = 1
    return dict(input_features=inf, attention_mask=am, decoder_input_ids=torch.tensor([pad(s, 2) for s in ids]),
                labels=torch.tensor([pad(s, -100) for s in labs]))
mode = sys.argv[1]
m = AutoModelForSpeechSeq2Seq.from_pretrained(mid, dtype=torch.bfloat16 if mode == 'lora' else torch.float32).to('mps')
if mode == 'lora':
    m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj']))
    m.print_trainable_parameters()
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-4 if mode == 'lora' else 1e-5)
b = {k: v.to('mps') for k, v in batch(read).items()}
b['input_features'] = b['input_features'].to(m.dtype if mode != 'lora' else torch.bfloat16)
steps = 30 if mode == 'lora' else 3
for s in range(steps):
    t = time.time(); loss = m(**b).loss; loss.backward(); opt.step(); opt.zero_grad(); torch.mps.synchronize()
    if s in (0, 1, 2, 9, 19, 29): print(f'step {s} loss {loss.item():.4f} {time.time()-t:.2f}s  mps_alloc {torch.mps.driver_allocated_memory()/2**30:.1f} GiB', flush=True)
