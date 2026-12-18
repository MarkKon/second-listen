"""Generate a private entropy inspector with the original correction UI."""
import json,os,sqlite3,wave
from pathlib import Path
import numpy as np
from moonshine_voice import Transcriber,ModelArch,get_model_for_language
os.umask(0o077)
root=Path.home()/'Library/Application Support/TypeWhisper'
db=sqlite3.connect((root/'history.store').as_uri()+'?mode=ro',uri=True)
model=Transcriber(*get_model_for_language('en',ModelArch.SMALL_STREAMING,include_word_timestamps=True),options={'word_timestamps':'true'})
s=Path('review-prototype.html').read_text()
a,b=s.split('const data=',1)
data,rest=b.split(';\nconst joinText',1)
clips=json.loads(data)
traces={d['id']:d for d in map(json.loads,open('traces.jsonl'))}
for c in clips:
 d=traces[c['id']]
 with wave.open(str(root/'audio'/c['filename'])) as f: samples=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2')/32768
 words=[w for l in model.transcribe_without_streaming(samples.tolist()).lines for w in l.words]
 assert [w.word for w in words]==d['words']
 c['entropy']=[dict(w=w.word,start=max(0,w.start-.9),end=w.end+.9,tokens=g,h=max([t[2] for t in g if any(ch.isalnum() for ch in t[0])] or [0])) for w,g in zip(words,d['tokens'])]
a=a.replace('<h1>Second listen</h1><p>Can you catch the important mistakes by listening only where the models disagree?</p>','''<h1>Decoder entropy</h1><p>Select a word to hear it and inspect its tokens. Higher bars mean more uncertainty.</p>''')
a=a.replace('<div class="row"><small id="stat">','''<div class="row" style="margin-top:12px"><b>Original Moonshine output</b><label>Highlight <select id="budget"><option value="2">top 2</option><option value="5">top 5</option><option value="1000">all</option></select></label></div>
<div id="heat" style="margin:15px 0;line-height:2.1"></div>
<div id="info" style="background:#f1f5f2;padding:14px;border-radius:10px"></div>
<small>Peak token entropy per word in bits. Punctuation is excluded from ranking. These are not error probabilities.</small>
<hr style="border:0;border-top:1px solid #d5ded8;margin:22px 0"><b>Review model disagreements</b>
<div class="row"><small id="stat">''')
rest=rest.replace('function load(){','''function inspectWord(word,listen){
 const ranked=[...c.entropy].sort((a,b)=>b.h-a.h);
 word=word||ranked[0];
 $('heat').replaceChildren();
 for(const t of c.entropy){
  const b=button(t.w,()=>inspectWord(t,true)),rank=ranked.indexOf(t)+1;
  b.title=rank+' · '+t.h.toFixed(2)+' bits';
  b.style.cssText='font:19px Georgia;padding:2px 3px 4px;border:none;border-radius:3px;background:'+(t===word?'#155e54':rank<=+$('budget').value?'#ffe5ab':'transparent')+';color:'+(t===word?'white':'inherit')+';background-image:linear-gradient(#d6891b,#d6891b);background-size:'+Math.min(100,t.h*20)+'% 3px;background-position:bottom left;background-repeat:no-repeat';
  $('heat').append(b,' ');
 }
 $('info').replaceChildren();
 let title=document.createElement('b');title.textContent='#'+(ranked.indexOf(word)+1)+'   '+word.w+'  ·  '+word.h.toFixed(2)+' bits';
 $('info').append(title,document.createElement('br'));
 for(const [piece,id,h,err] of word.tokens){
  let x=document.createElement('div');x.textContent=piece+'   ·   token '+id+'   ·   '+h.toFixed(2)+' bits   ·   selected token probability '+(100*(1-err)).toFixed(1)+'%';$('info').append(x)
 }
 if(listen)play(word.start,word.end)
}
$('budget').onchange=()=>inspectWord();
function load(){''').replace("$('other').textContent=c.raw;render()", "$('other').textContent=c.raw;render();inspectWord()")
rest=rest.replace('if(s&&c.manual==null)', 'if(false)')
Path('entropy-prototype.html').write_text(a+'const data='+json.dumps(clips).replace('<',r'\u003c')+';\nconst joinText'+rest)
