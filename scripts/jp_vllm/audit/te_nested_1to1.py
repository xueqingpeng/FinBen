"""Nested-term recall with one-to-one group matching (trial metric; scoring and tables unchanged). Puts its section in front of te_report.md (run te_nested.py first)."""
import contextlib,io,json,random
import numpy as np
from scipy.optimize import linear_sum_assignment
with contextlib.redirect_stdout(io.StringIO()): import te_nested as T   # groups(), the best-match version and its self-check; rewrites te_report.md
D,F,groups=T.D,T.F,T.groups
def nest(y):
    m = max(y, key=len)
    return [t for t in y if t != m]
def assign(g, p):
    if not g or not p:
        return {}
    J = np.array([[len(set(x) & set(y)) / len(set(x) | set(y)) for y in p] for x in g])
    r, c = linear_sum_assignment(-J)
    return {i: j for i, j in zip(r, c) if J[i, j] > 0}
def nested_recall_1to1(G, P, K):
    per_doc = []
    for g, p in zip(G, P):
        idx = [i for i, x in enumerate(g) if len(x) >= 2]
        if not idx:
            continue
        a = assign(g, p)
        s = []
        for i in idx:
            x = g[i]
            if i in a:
                yy = nest(p[a[i]])
                top = yy if K is None else yy[:K]
                s.append(len(set(x[1:]) & set(top)) / len(x[1:]))
            else:
                s.append(0.0)
        per_doc.append(sum(s) / len(s))
    return sum(per_doc) / len(per_doc)
def nested_prf_1to1(G, P):
    TP = FP = FN = 0
    for g, p in zip(G, P):
        a = assign(g, p)
        for i, x in enumerate(g):
            gn = set(x[1:]); pn = set(nest(p[a[i]])) if i in a else set()
            TP += len(gn & pn); FN += len(gn - pn); FP += len(pn - gn)
        for j, y in enumerate(p):
            if j not in a.values():
                FP += len(set(nest(y)))
    return TP, FP, FN
G=T.G0; ng=sum(map(len,G)); assert abs(nested_recall_1to1(G,G,None)-1)<1e-12 and nested_prf_1to1(G,G)==(661,0,0)
A=[];B=[];C=[];sens=[]; old={r[0]:r for r in T.A}
for m in old:
    P=[groups(json.loads(x)['answer']) for x in open(F+m+'/samples_JFTE.jsonl')]; assert len(P)==254
    v=[nested_recall_1to1(G,P,K) for K in(1,2,3,None)]; A.append([m]+v+old[m][4:]); assert v[3]<=old[m][4]+1e-12
    tp,fp,fn=nested_prf_1to1(G,P); assert tp+fn==661
    B.append([m,tp,fp,fn,tp/(tp+fp) if tp+fp else 0,tp/661,2*tp/(2*tp+fp+fn)])
    used=multi=claims=0
    for g,p in zip(G,P):
        c={}
        for x in g:
            if len(x)<2 or not p: continue
            h=[len(set(x[1:])&set(nest(y))) for y in p]
            if max(h): c[h.index(max(h))]=c.get(h.index(max(h)),0)+1
        used+=len(c); multi+=sum(n>1 for n in c.values()); claims+=sum(n for n in c.values() if n>1)
    n=sum(map(len,P)); C.append([m,n,n/ng,sum(len(p)>len(g) for g,p in zip(G,P)),sum(len(p)<len(g) for g,p in zip(G,P)),used,multi,claims,sum(len(assign(g,p)) for g,p in zip(G,P))])
    r=random.Random(0); q=[]
    for _ in range(5):  # equal totals can be reached by different assignments: how much does the order of the groups matter?
        g2=[r.sample(g,len(g)) for g in G]; p2=[r.sample(p,len(p)) for p in P]; q.append((nested_recall_1to1(g2,p2,3),nested_prf_1to1(g2,p2)[0]))
    sens.append([m,v[2],min(a for a,_ in q),max(a for a,_ in q),tp,min(b for _,b in q),max(b for _,b in q)])
rk=lambda c:{r[0]:1+sum(q[c]>r[c]+1e-12 for q in A) for r in A}
h,n1=rk(7+0) if False else rk(8),rk(3); bm={r[0]:1+sum(q[3]>r[3]+1e-12 for q in T.A) for r in T.A}
X=sorted(([m,h[m],n1[m],h[m]-n1[m],bm[m]] for m in h),key=lambda r:r[2]); tab=T.tab
o=['# JF-TE: trial metrics (scoring and tables unchanged)','','## Main: nested-term recall with one-to-one group matching','',f'Every gold group ({ng}, also those of one term) and predicted group of a document is matched once by the largest total Jaccard; scored are the 473 gold groups with nested terms (133 documents, 661 nested terms).','']
o+=tab(['key','1:1 R@1','1:1 R@2','1:1 R@3','1:1 R, no cut','best-match R, no cut (for comparison)','HR@1','HR@5','HR@10'],A,['.4f']*8)
o+=['','### Nested terms under the matching, micro over 254 documents','']+tab(['key','TP','FP','FN','P','R','F1'],B,['d','d','d','.4f','.4f','.4f'])
o+=['','### Grouping','','Best match: for each gold group with nested terms, the first predicted group with the most hits (no cut), if it has any.','']+tab(['key','predicted groups','/ gold groups','docs with more groups than gold','docs with fewer','predicted groups that are a best match','of these for 2 or more gold groups','gold groups they serve','1:1 matched pairs'],C,['d','.2f']+['d']*6)
o+=['','### Rank, HR@10 against 1:1 R@3','']+tab(['key','rank HR@10','rank 1:1 R@3','change','rank best-match R@3'],X,['d','d','+d','d'])
o+=['','### Do ties in the matching matter? Five random orders of the groups','']+tab(['key','1:1 R@3','min','max','TP','min','max'],sens,['.4f']*3+['d']*3)
new='\n'.join(o); prev=open(F+'te_report.md').read().replace('# JF-TE: trial metrics (scoring and tables unchanged)','# For comparison: nested-term recall with the best predicted group',1)
open(F+'te_report.md','w').write(new+'\n\n'+prev); print(new)
