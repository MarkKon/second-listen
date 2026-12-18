import json
from collections import Counter
import numpy as np
from scipy.stats import rankdata

def evaluate(rows,k):
    blocks=[]
    for d in rows:
        s=np.array([v[k] for v in d['scores']])
        y=np.isin(np.arange(len(s)),d['bad']).astype(int)
        order=np.argsort(-s,kind='stable')
        blocks.append((s,y,order))
    s,y,_=[np.concatenate(x) for x in zip(*blocks)]
    n=len(s);m=y.sum()
    auc=(rankdata(s)[y==1].sum()-m*(m+1)/2)/(m*(n-m))
    order=np.argsort(-s,kind='stable')
    ap=(np.cumsum(y[order])/(1+np.arange(n))@y[order])/m
    top=order[:round(n/10)]
    local=np.array([[y[o[:2]].sum(),min(len(y),2),y.sum(),y.mean()*min(len(y),2)] for s,y,o in blocks])
    hits,count,total,expected=local.sum(axis=0)
    boot=local[np.random.default_rng(42).integers(len(rows),size=(3000,len(rows)))].sum(axis=1)
    ci=np.percentile((boot[:,0]-boot[:,3])/boot[:,1],[2.5,97.5])
    print('feature',k,'auc,AP', round(auc,3),round(ap,3),'top tenth',y[top].sum(),len(top),'two per clip',int(hits),int(count),'random expectation',round(expected,2),'precision gain CI',np.round(ci,3))
    if k==0:
        print('entropy bins',[(i,int(y[(s>=i)&(s<i+1)].sum()),int(((s>=i)&(s<i+1)).sum())) for i in range(7)])
        print('low entropy misses',sum((s<0.5)&(y==1)))
rows=[json.loads(l) for l in open('traces.jsonl')]
print(Counter(d['kind'] for d in rows))
for kind in ['personal','read']:
    group=[d for d in rows if d['kind']==kind and d['scores']]
    if not group:continue
    print(kind,len(group),sum(d['length'] for d in group),'seconds, words, emitted errors, omissions, tokens',sum(len(d['hyp']) for d in group),sum(len(d['bad']) for d in group),sum(d['missing'] for d in group),sum(len(g) for d in group for g in d['tokens']))
    for k in range(3): evaluate(group,k)
    for threshold in (1.5,2,2.5):
        selections=[[j in d['bad'] for j in sorted(range(len(d['scores'])),key=lambda j:-d['scores'][j][0])[:2] if d['scores'][j][0]>=threshold] for d in group]
        print('threshold, flagged, hits, clips with no hints',threshold,sum(map(len,selections)),sum(map(sum,selections)),sum(not a for a in selections))
