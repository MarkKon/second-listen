from pathlib import Path
import sqlite3, wave, random, re, sys, time, statistics
import numpy as np
from rapidfuzz.distance import Levenshtein
from moonshine_voice import Transcriber, ModelArch, get_model_for_language
root=Path.home()/'Library/Application Support/TypeWhisper'
db=sqlite3.connect((root/'history.store').as_uri()+'?mode=ro',uri=True)
rows={}
for i,f,t in db.execute('select z_pk,zaudiofilename,zrawtext from ztranscriptionrecord where zaudiofilename is not null and z_pk<=1356 order by z_pk'):
 p=root/'audio'/f
 if not p.exists() or not t: continue
 with wave.open(str(p)) as w:
  assert (w.getframerate(),w.getnchannels(),w.getsampwidth())==(16000,1,2)
  rows[i]=(p,t,w.getnframes()/16000)
print(len(rows),sum(x[2] for x in rows.values()))
ids=random.Random(18).sample([i for i,(_,_,d) in rows.items() if 3<=d<=40],40)
print('seconds',sum(rows[i][2] for i in ids))
def words(t):return re.findall('[a-z0-9]+',t.lower().replace("’","").replace("'",""))
model=Transcriber(*get_model_for_language('en',ModelArch.SMALL_STREAMING,include_word_timestamps=True),options={'word_timestamps':'true'})
for i in [1356,1044,1015]:
 with wave.open(str(rows[i][0])) as w:a=(np.frombuffer(w.readframes(w.getnframes()),dtype='<i2')/32768).tolist()
 ws=[w for l in model.transcribe_without_streaming(a).lines for w in l.words]
 print(i,len(ws),set(w.confidence for w in ws),[(w.word,round(w.confidence,4)) for w in ws if w.word.lower().strip('.,?!') in 'picks text speech fine-tuning codex anticorvity saul voice'.split()])
