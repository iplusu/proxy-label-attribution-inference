"""Post hoc, after the result was known; existing labels only. Per-word adherence threshold vs observed adherence.

Threshold: smallest mean shift on posts containing the word at which random overrides of gold labels (classification
split, resampled to the evaluation size) give a positive 95% interval in at least 95% of 60 draws, by bisection.
raw = change in positive rate from gold to LLM labels on posts containing the word; net = raw minus the same change on
all other posts; * = above threshold; G = checklist, N = neutral prompt. Words are masked in the output."""
import sys, json; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, g2_guideline as g
w1=g.w1; plan=json.loads((g.R/'plan.json').read_text()); rng=np.random.default_rng(77); REPS=60
def ci_sign(X,y,j):
    b,s=w1.fit(X,y); lo,hi=b[j]-1.96*s[j],b[j]+1.96*s[j]; return 1 if lo>0 else -1 if hi<0 else 0
for t in g.TASKS:
    tx,gd,q=g.texts(t),g.gold(t),plan[t]; words=q['targets']+q['off']; nt=len(q['targets'])
    cls=[k for k in q['cls'] if gd[k] is not None]; L={a:{r['id']:r['y'] for r in map(json.loads,open(g.R/f'labels/{t}_{a}.jsonl'))} for a in 'NG'}
    ev=[k for k in q['ev'] if gd[k] is not None and L['G'][k]>=0 and L['N'][k]>=0]
    Xc=g.design(tx,cls,words); yc=np.array([gd[k] for k in cls],float); X=g.design(tx,ev,words); y=np.array([gd[k] for k in ev],float); n=len(ev)
    F={a:np.array([L[a][k] for k in ev],float) for a in 'NG'}
    for j in g.classify(Xc,yc,nt):
        def power(sh):                                   # sh = target mean shift on triggered items
            base=yc[Xc[:,j+1]==1].mean(); p=min(1,sh/(1-base)); c=0
            for _ in range(REPS):
                i=rng.integers(0,len(cls),n); Xi,yi=Xc[i],yc[i].copy(); m=(Xi[:,j+1]==1)&(rng.random(n)<p); yi[m]=1; c+=ci_sign(Xi,yi,j)==1
            return c/REPS
        lo,hi=0.,1-yc[Xc[:,j+1]==1].mean()
        for _ in range(7):
            m=(lo+hi)/2
            if power(m)>=.95: hi=m
            else: lo=m
        T=X[:,j+1]==1; r=[]
        for a in 'GN':
            raw=F[a][T].mean()-y[T].mean(); net=raw-(F[a][~T].mean()-y[~T].mean()); r.append(f"{a}: raw {raw:+.3f}{'*' if raw>hi else ' '} net {net:+.3f}{'*' if net>hi else ' '} sign {ci_sign(X,F[a],j):+d}")
        print(t,words[j][0]+'**'+words[j][-1],'threshold %.3f'%hi,'gold sign',ci_sign(X,y,j),'|',' | '.join(r),flush=True)
