"""Exploratory comparison of attribution magnitudes and ranks (see ../README.md, section 7).
usage: mag.py <wrench_lf_check dir> <guideline_check dir> <task> [out dir]"""
import sys, json, importlib.util
from pathlib import Path
import numpy as np
from scipy.stats import norm, spearmanr
W=Path(__file__).resolve().parent; WR,HD=Path(sys.argv[1]),Path(sys.argv[2]); task=sys.argv[3]
def mod(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
if task in ('imdb','yelp','youtube','sms'):
    w1=mod('w1_wrench',WR/'w1_wrench.py'); X,y,f,words,npol,_=w1.load(task,True); src={'LF':f}
else:
    w1=mod('w1_wrench',HD/'w1_wrench.py'); g2=mod('g2',HD/'g2_guideline.py'); q=json.loads((HD/'plan.json').read_text())[task]
    tx,g=g2.texts(task),g2.gold(task); words=q['targets']+q['off']; npol=len(q['targets'])
    L={a:{r['id']:r['y'] for r in map(json.loads,open(HD/f'labels/{task}_{a}.jsonl')) if r['y']!=-2} for a in 'NG'}
    ev=[k for k in q['ev'] if g[k] is not None and L['G'][k]>=0 and L['N'][k]>=0]
    X=g2.design(tx,ev,words); y=np.array([g[k] for k in ev],float); src={a:np.array([L[a][k] for k in ev],float) for a in 'NG'}
n,d=len(X),len(words); sc=np.abs(X[:,1:]-X[:,1:].mean(0)).mean(0); zb=norm.ppf(1-.05/(2*d)); rng=np.random.default_rng([20261229,sum(map(ord,task))])
at=lambda i,t:w1.fit(X[i],t[i])[0]*sc
sh=lambda a:a/np.abs(a).sum()
def met(a,b):
    A,B=np.abs(a),np.abs(b); return [len(set(np.argsort(-A)[:10])&set(np.argsort(-B)[:10])),spearmanr(A,B)[0],np.abs(sh(b))[:npol].sum()]
al=np.arange(n); full={'gold':at(al,y),**{k:at(al,v) for k,v in src.items()}}
bg,sg=w1.fit(X,y); decl=w1.signs(bg,sg,norm.ppf(1-.05/(4*d)))!=0
res=dict(task=task,n=n,d=d,npol=npol,declared=int(decl.sum()),cond={})
T={'gold':[],**{k:[] for k in src}}; null=[]
for r in range(200):
    p=rng.permutation(n); a,b=p[:n//2],p[n//2:]; ga=at(a,y)
    for k,t in dict(gold=y,**src).items(): T[k].append(met(ga,at(b,t)))
    if r<20:
        ba,sa=w1.fit(X[a],y[a]); bb,sb=w1.fit(X[b],y[b]); u,v=ba*sc,bb*sc
        null.append(int((np.abs(sh(u)-sh(v))/np.sqrt((sa*sc/np.abs(u).sum())**2+(sb*sc/np.abs(v).sum())**2)>zb).sum()))
T={k:np.array(v) for k,v in T.items()}
B={k:[] for k in full}
for r in range(400):
    i=rng.integers(0,n,n); B['gold'].append(at(i,y))
    for k,t in src.items(): B[k].append(at(i,t))
S={k:np.array([sh(a) for a in v]) for k,v in B.items()}
def comp(k0,k1):
    a,b=full[k0],full[k1]; D=sh(b)-sh(a); se=(S[k1]-S[k0]).std(0,ddof=1); ch=np.abs(D)>zb*se
    ratio=np.abs(sh(b))/np.abs(sh(a)); big=ch&decl&((ratio<=.5)|(ratio>=2)); m=met(a,b)
    ps=np.abs(S[k1])[:,:npol].sum(1)-np.abs(S[k0])[:,:npol].sum(1); o=np.argsort(-np.abs(D))[:8]
    ra,rb=(np.argsort(np.argsort(-np.abs(x)))+1 for x in (a,b))
    return dict(top10=m[0],rho=float(m[1]),polshare=[float(np.abs(sh(x))[:npol].sum()) for x in (a,b)],polshare_diff_ci=[float(q) for q in np.quantile(ps,[.025,.975])],
      changed=int(ch.sum()),changed_policy=int(ch[:npol].sum()),big=int(big.sum()),big_policy=int(big[:npol].sum()),
      movers=[dict(w=words[j],pol=bool(j<npol),share=[round(float(sh(a)[j]),4),round(float(sh(b)[j]),4)],rank=[int(ra[j]),int(rb[j])]) for j in o])
for k in src:
    df=T[k]-T['gold']; c=comp('gold',k)
    c['split']={m:dict(gold=float(T['gold'][:,j].mean()),ann=float(T[k][:,j].mean()),diff=float(df[:,j].mean()),ci=[float(q) for q in np.quantile(df[:,j],[.025,.975])]) for j,m in enumerate(('top10','rho','polshare'))}
    res['cond'][k]=c
if 'G' in src: res['cond']['G_vs_N']=comp('N','G')
res['null_changed']=[float(np.mean(null)),int(max(null))]
json.dump(res,open(Path(sys.argv[4] if len(sys.argv)>4 else W/'out')/f'out_{task}.json','w'),indent=1,ensure_ascii=False); print(task,'done')
