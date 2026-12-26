import sys,re; sys.path.insert(0,'.'); import numpy as np, pandas as pd, pilot as P
p=pd.read_csv('results/paired_sst2.csv').iloc[:30]; pt=lambda c:p[c].str.split().str[0].astype(float)
print('point-sign same P1/P2',(np.sign(pt('P1'))==np.sign(pt('P2'))).sum(),'P0/P2',(np.sign(pt('P0_gold'))==np.sign(pt('P2'))).sum(), p[p.P1_sign!=p.P2_sign][['feature','P0_gold','P1','P2']].values.tolist())
X,y,Pr,bt,tr,pol,W,_,_=P.text(); f=Pr['P2']; pol=np.array(pol); pn=np.array([j for j in pol if tr[j]!=0]); N=len(X); d=X.shape[1]
def at(lam,G):
    n=len(G); w=np.full(N,lam/N); th=P.fit(np.vstack([X,X[G],X[G]]),np.r_[f,f[G],y[G]],np.r_[w,np.full(n,-lam/n),np.full(n,1/n)])
    Hi=np.linalg.inv(P.hess(X,th)); U=-P.score(X,f,th)@Hi; Y=-P.score(X[G],y[G],th)@Hi; u=lam*U; v=Y-lam*U[G]
    c=((u[G]-u[G].mean(0))*(v-v.mean(0))).sum(0)/(n-1); return th,np.sqrt(np.clip(u.var(0,ddof=1)/N+v.var(0,ddof=1)/n+2*c/N,1e-18,None))
for n in (400,1600):
    R=[]
    for s in range(50):
        G=np.random.default_rng(1000*n+s).choice(N,n,replace=False)
        Q=[at(l,G) for l in (0,.25,.5,.75,1)]; T=np.array([q[0] for q in Q]); S=np.array([q[1] for q in Q]); k=S.argmin(0); th=T[k,range(d)]; se=S[k,range(d)]
        D=P.signs(th,se); m=P.metrics(D,tr,se,th,bt,np.isin(np.arange(1,d),pol)); R.append([(D[pn]==tr[pn]).mean(),m['recall'],m['wrong'],m['target_wrong'],m['coverage']])
    print(n,'pf-lambda policy recall, recall, wrong, tgt-wrong, cov',np.round(np.mean(R,0),3),flush=True)
