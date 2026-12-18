import json,wave,sqlite3
from pathlib import Path
import numpy as np
from moonshine_voice import Transcriber,ModelArch,get_model_for_language
root=Path.home()/'Library/Application Support/TypeWhisper'
db=sqlite3.connect((root/'history.store').as_uri()+'?mode=ro',uri=True)
model=Transcriber(*get_model_for_language('en',ModelArch.SMALL_STREAMING,include_word_timestamps=True),options={'word_timestamps':'true'})
for row in list(open('traces.jsonl'))[:3]:
 d=json.loads(row)
 name,=db.execute('select zaudiofilename from ztranscriptionrecord where z_pk=?',(d['id'],)).fetchone()
 with wave.open(str(root/'audio'/name)) as f: samples=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2')/32768
 words=[w.word for l in model.transcribe_without_streaming(samples.tolist()).lines for w in l.words]
 assert words==d['words']
 print(d['id'],len(words),'stock words identical')
