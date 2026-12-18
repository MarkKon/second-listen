"""Run from this directory with .venv/bin/python extract.py"""
import io,json,os,re,struct,sys,sqlite3,tempfile,random
from pathlib import Path
import numpy as np
import soundfile as sf
from rapidfuzz.distance import Levenshtein
sys.path.insert(0,'build/python')
from moonshine_voice import Transcriber,ModelArch,get_model_for_language
os.umask(0o077)
model=Transcriber(*get_model_for_language('en',ModelArch.SMALL_STREAMING,include_word_timestamps=True),options={'word_timestamps':'true','use_speculative_decoding':'false'})

def norm(t):
    return re.findall(r"[a-z0-9]+",t.lower().replace("’","").replace("'",""))

def parse(f):
    words=[]
    while header:=f.read(16):
        step,t,n,l=struct.unpack('4i',header)
        piece=f.read(l).decode(errors='replace')
        z=np.frombuffer(f.read(n*4),dtype='<f4').astype(float)
        assert n==32768 and z.argmax()==t and np.isfinite(z).all()
        if t==2:continue
        z-=z.max()
        p=np.exp(z);p/=p.sum()
        h=(np.log(1/p[t])-p@z)/np.log(2)
        if step==0 or piece.startswith('▁'): words.append([])
        words[-1].append([piece.replace('▁',''),int(t),float(h),float(1-p[t])])
    return words

def run(i,a,ref):
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'trace'
        os.environ['MS_TRACE']=str(path)
        result=model.transcribe_without_streaming(a.tolist())
        with path.open('rb') as f: groups=parse(f)
        if i==1356: path.replace('example-logits.bin')
    actual=[w.word for line in result.lines for w in (line.words or [])]
    tokens=[g for g in groups if ''.join(x[0] for x in g).strip()]
    decoded=[''.join(x[0] for x in g).strip() for g in tokens]
    if norm(' '.join(decoded))!=norm(' '.join(actual)) and norm(' '.join(decoded))!=norm(' '.join(l.text for l in result.lines)):
        print('alignment mismatch',i,len(actual),len(decoded),flush=True)
        return
    hyp=[];scores=[]
    for w,g in zip(decoded,tokens):
        lexical=[r for r in g if norm(r[0])]
        for part in norm(w):
            hyp.append(part)
            scores.append([max(r[2] for r in lexical),lexical[0][2],max(r[3] for r in lexical),len(lexical)])
    edits=Levenshtein.editops(hyp,norm(ref))
    bad=[e.src_pos for e in edits if e.tag!='insert']
    return dict(id=i,words=decoded,tokens=tokens,hyp=hyp,scores=scores,bad=bad,missing=len(edits)-len(bad),length=len(a)/16000)

def items():
    root=Path.home()/'Library/Application Support/TypeWhisper'
    db=sqlite3.connect((root/'history.store').as_uri()+'?mode=ro',uri=True)
    rows={i:(root/'audio'/f,t) for i,f,t in db.execute('select z_pk,zaudiofilename,zrawtext from ztranscriptionrecord where zaudiofilename is not null and z_pk<=1356 order by z_pk') if t and (root/'audio'/f).exists()}
    ids=random.Random(18).sample([i for i,(p,t) in rows.items() if 3<=sf.info(p).duration<=40],100)
    for i in [1356,1044,1015]+ids:
        p,t=rows[i];yield i,p,t,('case' if i in (1356,1044,1015) and i not in ids else 'personal')
    import pyarrow.parquet as pq
    for d in pq.read_table('speech.parquet').to_pylist():
        yield d['id'],io.BytesIO(d['audio']['bytes']),d['text'],'read'

if __name__=='__main__':
    seen={json.loads(row)['id'] for row in open('traces.jsonl')} if Path('traces.jsonl').exists() else set()
    with open('traces.jsonl','a') as f:
        for i,p,t,kind in items():
            if i in seen:continue
            seen.add(i)
            a,sr=sf.read(p);assert sr==16000 and a.ndim==1
            r=run(i,a,t)
            if r:
                print(json.dumps(dict(r,kind=kind)),file=f,flush=True)
            if len(seen)%20==0:print(len(seen),flush=True)
