"""JF-TE with the official nested-term metric (jp_utils.term_nested_agg), from the stored answers of a run; no model, no request.
Writes the scores into results.json, te_nested.md (table, change against the trial, order and tie checks) and te_nested_docs/<key>.jsonl (every document).
The state before is copied to te_before_nested/ once."""
import json,os,pathlib,random,shutil,sys
from fractions import Fraction
from multiprocessing import Pool
import numpy as np
from scipy.optimize import linear_sum_assignment
D=pathlib.Path(os.environ['EBISU_ROOT']); F=D/'results/full-rec-1'; O=F/'te_before_nested'; sys.path.insert(0,str(D/'FinBen/tasks/jp')); import jp_utils as U
KEYS=[l.split('\t')[0] for l in open(D/'FinBen/scripts/jp_vllm/models.tsv') if l[0]!='#']
R4=['nested_r_at_1','nested_r_at_2','nested_r_at_3','nested_r_all']; CN=['nested_tp','nested_fp','nested_fn']; PRF=['nested_precision','nested_recall','nested_f1']
long_=lambda y:max(y,key=len)
def optimum(g,p,extra=None):   # total of the best assignment by the rule, with a much smaller further weight
    J=np.array([[len(set(x)&set(y))/len(set(x)|set(y)) for y in p] for x in g]); E=np.array([[x[0]==long_(y) for y in p] for x in g]); W=J+U.SAME_MAXIMAL_BONUS*E
    r,c=linear_sum_assignment(-(W if extra is None else W+1e-9*extra)); return J,r,c
def one(k):
    S=[json.loads(l) for l in open(F/k/'samples_JFTE.jsonl')]; assert len(S)==254; items=[(x['gold'],x['answer']) for x in S]; new=U.term_nested_agg(items); docs=[]; ties=[]; tot={a:{b:0.0 for b in R4+['nested_tp']} for a in ('lo','hi')}
    for x in S:
        d=U.term_nested_doc(x['gold'],x['answer']); g,p,m=U._match_groups(U._term_groups(x['gold']),U._term_groups(x['answer'])); jac=lambda i,j:Fraction(len(set(g[i])&set(p[j])),len(set(g[i])|set(p[j])))
        docs.append({'id':x['id'],**d,'gold_groups':g,'predicted_groups':p,'pairs':[[i,j,float(jac(i,j))] for i,j in sorted(m.items())]})
        if not g or not p: 
            for a in tot: 
                for b in R4+['nested_tp']: tot[a][b]+=d[b] or 0
            continue
        J=np.array([[float(jac(i,j)) for j in range(len(p))] for i in range(len(g))]); r,c=linear_sum_assignment(-J)
        assert sum(jac(i,j) for i,j in zip(r,c))==sum(jac(i,j) for i,j in m.items()),(k,x['id'],'the bonus changed the total Jaccard')
        hit={b:np.array([[len(set(u[1:])&set([t for t in v if t!=long_(v)][:K])) for v in p] for u in g],float) for b,K in zip(R4+['nested_tp'],(1,2,3,None,None))}; n=sum(len(u)>1 for u in g)
        for b in R4: hit[b]/=np.array([[max(len(u)-1,1)*max(n,1)] for u in g])
        t=[]
        for b,X in hit.items():
            X=X*(J>0)
            for a,sg in (('lo',-1),('hi',1)): _,r,c=optimum(g,p,sg*X); v=X[r,c].sum(); tot[a][b]+=v; t.append(v)
        if any(abs(a-b)>1e-9 for a,b in zip(t[::2],t[1::2])): ties.append(x['id'])
    n=sum(d['nested_r_all'] is not None for d in docs); rg={b:[tot[a][b]/(1 if b=='nested_tp' else n) for a in ('lo','hi')] for b in R4+['nested_tp']}; assert all(l-1e-9<=new[b]<=h+1e-9 for b,(l,h) in rg.items()),(k,rg)
    r=random.Random(0); sh=lambda a:json.dumps(r.sample(q:=U._parse_term_structure(a),len(q)),ensure_ascii=False); same=all(U.term_nested_agg([(sh(a),sh(b)) for a,b in items])==new for _ in range(5))
    return k,new,docs,ties,rg,same,items
if __name__=='__main__':
    if not O.exists():
        O.mkdir(); [shutil.copy2(F/f,O/f) for f in ('metrics_all.md','summary.md','summary.json','audit_final.md')]; shutil.copytree(F/'audit_parts',O/'audit_parts')
        for k in KEYS: (O/k).mkdir(); shutil.copy2(F/k/'results.json',O/k/'results.json')
        (O/'README').write_text('Before the one-to-one nested-term metric replaced HR@K in JF-TE (2026-12-30): tables, audit and results.json. The answers are the same.\n')
    with Pool(int(os.environ.get('SLURM_CPUS_PER_TASK',4))) as q: Z=q.map(one,KEYS,1)
    gold=[(a,a) for a,_ in Z[0][6]]; g1=U.term_nested_agg(gold); print('gold copied:',g1); (F/'te_nested_docs').mkdir(exist_ok=True)
    t=(F/'te_report.md').read_text(); cells=lambda s:{(c:=[x.strip() for x in l.strip('| ').split('|')])[0]:c[1:] for l in s.splitlines() if l.startswith('| ') and l.count('|')>3}
    a=cells(t.split('### Nested terms under')[0]); b=cells(t.split('### Nested terms under')[1].split('###')[0]); T={k:dict(zip(R4+CN+PRF,a[k][:4]+b[k])) for k in KEYS}
    f=lambda n,v:str(v) if n in CN else f'{v:.4f}'; row=lambda *x:'| '+' | '.join(map(str,x))+' |'; hd=lambda *x:[row(*x),'|'+'---|'*len(x)]
    o=['# JF-TE: official metrics','','Maximal terms: F1, micro over the 254 documents. Nested terms: recall and P / R / F1 after a one-to-one matching of the gold and predicted groups of each document (definition: `term_nested_doc` and `_match_groups` in `tasks/jp/jp_utils.py`).','',f"Gold copied as the prediction: R@1 {g1['nested_r_at_1']:.4f}, R@2 {g1['nested_r_at_2']:.4f}, R@3 {g1['nested_r_at_3']:.4f}, R no cut {g1['nested_r_all']:.4f}, TP {g1['nested_tp']}, FP {g1['nested_fp']}, FN {g1['nested_fn']}, P / R / F1 {g1['nested_precision']:.4f} / {g1['nested_recall']:.4f} / {g1['nested_f1']:.4f}.",'']
    o+=hd('key','max-F1','nested R@1','nested R@2','nested R@3','nested R, no cut','TP','FP','FN','nested P','nested R (micro)','nested F1')+[row(k,f"{U.term_max_prf(it)['f1']:.4f}",*(f(n,v[n]) for n in R4+CN+PRF)) for k,v,_,_,_,_,it in Z]
    ch=[(k,n,T[k][n],f(n,v[n])) for k,v,*_ in Z for n in R4+CN+PRF if T[k][n]!=f(n,v[n])]
    o+=['','## Changes against the trial (no rule for ties)','',f'{len(set(c[0] for c in ch))} of 25 models; all other numbers are the same.','']+hd('key','number','trial','official','change')+[row(k,n,x,y,f'{float(y)-float(x):+.0f}' if n in CN else f'{float(y)-float(x):+.4f}') for k,n,x,y in ch]
    o+=['','## Order of the groups','',f"Five random orders of the gold and predicted groups: all numbers identical in {sum(z[5] for z in Z)} of 25 models."]
    o+=['','## Ties that remain after the rule','','Documents in which solutions with the same total Jaccard and the same number of equal maximal terms give different scores. The solver settles them on the sorted groups; the ranges are over all such solutions.','']+hd('key','document ids','R@1 range','R@3 range','R no cut range','TP range')+[row(k,', '.join(map(str,ti)),*(f'{rg[b][0]:.4f}–{rg[b][1]:.4f}' for b in ('nested_r_at_1','nested_r_at_3','nested_r_all')),'{:.0f}–{:.0f}'.format(*rg['nested_tp'])) for k,_,_,ti,rg,_,_ in Z if ti]
    (F/'te_nested.md').write_text('\n'.join(o)+'\n'); print('\n'.join(o))
    for k,v,docs,_,_,_,it in Z:
        (F/'te_nested_docs'/f'{k}.jsonl').write_text(''.join(json.dumps(d,ensure_ascii=False)+'\n' for d in docs)); p=F/k/'results.json'; r=json.loads(p.read_text()); q=r['results']['JFTE']
        assert abs(q['term_max_f1,none']-U.term_max_f1_agg(it))<1e-12,k
        if 'term_hr,none' in q: assert all(abs(U.term_hr_old_agg(it)[a]-b)<1e-12 for a,b in q['term_hr,none'].items()),k; q['term_hr_old,none']=q.pop('term_hr,none')
        q['term_nested,none']=v; q['term_nested_note']='rescored from the stored answers'; p.write_text(json.dumps(r,indent=2,ensure_ascii=False))
