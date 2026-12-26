import os,sys,numpy as np
sys.dont_write_bytecode=True
import g1_lambda as g, pilot as P
X,y,Pr,b=P.synthetic(N=8000,seed=77); t=np.sign(P.THETA).astype(int)
# pipeline smoke on synthetic data only; no SST-2 access
rows=[r for n in g.BUDGETS for s in range(4) for r in g.one((X,y,Pr["P2"],t,P.THETA,[2,6],n,s))]
assert len(rows)==2*4*9
s=g.summarize(rows,reps=200); br,c=g.branch(s); assert len(c)==8 and br in("PASS","NOT_PASS")
# branch logic: all-true gives PASS, each single violation gives NOT_PASS
import copy
ok=copy.deepcopy(s)
for n in g.BUDGETS:
    ok[f"primary|{n}|diff_crossfit_minus_shared|pol_recall"]=[.2,.1,.3]; ok[f"primary|{n}|diff_crossfit_minus_gold_only|pol_recall"]=[0,-.04,.04]
    ok[f"primary|{n}|diff_crossfit_minus_gold_only|pol_wrong"]=[0,-.01,.01]; ok[f"primary|{n}|crossfit"]["wrong"]=.02
assert g.branch(ok)[0]=="PASS"
for n in g.BUDGETS:
    for k,v in((f"primary|{n}|diff_crossfit_minus_shared|pol_recall",[.2,-.01,.3]),(f"primary|{n}|diff_crossfit_minus_gold_only|pol_recall",[0,-.06,.1]),(f"primary|{n}|diff_crossfit_minus_gold_only|pol_wrong",[0,0,.03])):
        z=copy.deepcopy(ok); z[k]=v; assert g.branch(z)[0]=="NOT_PASS"
    z=copy.deepcopy(ok); z[f"primary|{n}|crossfit"]["wrong"]=.0201; assert g.branch(z)[0]=="NOT_PASS"
print("SMOKE PASS")
