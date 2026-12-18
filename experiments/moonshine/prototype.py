"""Generate a private, standalone review prototype from TypeWhisper history."""
import base64, json, os, re, sqlite3, sys, wave
from difflib import SequenceMatcher
from pathlib import Path
import numpy as np
from moonshine_voice import Transcriber, ModelArch, get_model_for_language

os.umask(0o077)
root = Path.home() / "Library/Application Support/TypeWhisper"
db = sqlite3.connect((root/"history.store").as_uri()+"?mode=ro", uri=True)
model = Transcriber(*get_model_for_language("en", ModelArch.SMALL_STREAMING,
                    include_word_timestamps=True), options={"word_timestamps":"true"})
def norm(s):
    return re.sub(r"[^\w]", "", s.casefold())

def example(i):
    name, raw = db.execute("SELECT zaudiofilename,zrawtext FROM ztranscriptionrecord WHERE z_pk=?", (i,)).fetchone()
    path = root/"audio"/Path(name).name
    with wave.open(str(path)) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16000,1,2)
        samples = np.frombuffer(f.readframes(f.getnframes()),dtype="<i2")/32768
    words = [w for line in model.transcribe_without_streaming(samples.tolist()).lines for w in line.words]
    a, b = [w.word for w in words], raw.split()
    duration = len(samples)/16000
    chunks = []
    for op,x,y,u,v in SequenceMatcher(None,list(map(norm,a)),list(map(norm,b)),autojunk=False).get_opcodes():
        start = words[x].start if x<len(words) else duration
        end = words[y-1].end if y>x else start
        alt = ' '.join(b[u:v])
        source = ' '.join(a[x:y])
        priority = max([len(norm(t)) for t in a[x:y]+b[u:v]] or [0])
        if op=='replace': priority+=3
        chunks.append(dict(original=source, alternative=alt, different=op!='equal',
                           start=max(0,start-1.15),end=min(duration,end+1.15),priority=priority))
    scores = sorted(set(w.confidence for w in words))
    print(i,len(words),scores,sum(c['different'] for c in chunks),'differences')
    return dict(id=i,filename=name,chunks=chunks,raw=raw,count=len(words),scores=scores,
                audio=base64.b64encode(path.read_bytes()).decode(),
                peaks=[round(float(abs(p).max())**.55,3) for p in np.array_split(samples,180)])
ids = list(map(int,sys.argv[1:])) or [1356,1044,1015]
examples = [example(i) for i in ids]
out = Path(__file__).with_name('review-prototype.html')
out.write_text(out.with_name('review.template').read_text().replace('DATA_HERE',json.dumps(examples).replace('<',r'\u003c')))
out.chmod(0o600)
