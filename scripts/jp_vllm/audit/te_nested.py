"""Nested-term recall per group for JF-TE (trial metric; scoring and tables unchanged). Writes te_report.md = this + te_trials.md."""
import os,collections,json,sys
D=os.environ['EBISU_ROOT']+'/'; F=D+'results/full-rec-1/'; sys.path.insert(0,D+'FinBen/tasks/jp')
import jp_utils as U
def groups(a):
    out = []
    for g in U._parse_term_structure(a):
        seen = []
        for t in g:
            n = U._normalize_term_text(t)
            if n and n not in seen:
                seen.append(n)
        if seen:
            out.append(seen)
    return out
def nested_recall_at_k(G, P, K):
    per_doc = []
    for g, p in zip(G, P):
        gg = [x for x in g if len(x) >= 2]
        if not gg:
            continue
        s = []
        for x in gg:
            best = 0.0
            for y in p:
                m = max(y, key=len)
                yy = [t for t in y if t != m]
                top = yy if K is None else yy[:K]
                best = max(best, len(set(x[1:]) & set(top)) / len(x[1:]))
            s.append(best)
        per_doc.append(sum(s) / len(s))
    return sum(per_doc) / len(per_doc)
S={r['key']:r for r in json.load(open(F+'summary.json')) if r['task']=='JFTE'}
rest=lambda y:[t for t in y if t!=max(y,key=len)]
A=[];B=[];C=[];G0=None
for l in open(D+'FinBen/scripts/jp_vllm/models.tsv'):
    if l.startswith('#'): continue
    m=l.split('\t')[0]; s=[json.loads(x) for x in open(F+m+'/samples_JFTE.jsonl')]; assert len(s)==254
    G=[groups(x['gold']) for x in s]; P=[groups(x['answer']) for x in s]; assert G0 in(None,G)
    if G0 is None:
        G0=G; gg=[x for g in G for x in g if len(x)>=2]; one=[[list(x[1:]) for x in g if len(x)>=2] for g in G]
        docs=[[x for x in g if len(x)>=2] for g in G]; docs=[d for d in docs if d]
        chk=(len(gg),len(docs),dict(sorted(collections.Counter(map(len,gg)).items())),sum(len(x)-1 for x in gg),[round(sum(sum(min(K,len(x)-1)/(len(x)-1) for x in d)/len(d) for d in docs)/len(docs),3) for K in(1,2,3)])
        print('self-check',chk); assert chk==(473,133,{2:339,3:95,4:27,5:9,6:3},661,[.845,.960,.991]),'does not match the given numbers'
        assert nested_recall_at_k(G,[[[('x'*99)]+x[1:] for x in g if len(x)>=2] for g in G],3).__round__(3)==.991
        print('gold: first term is not the longest in',sum(len(x[0])<max(map(len,x)) for x in gg),'nested groups; perfect copy of gold, K=None:',nested_recall_at_k(G,G,None))
    r=S[m]; A.append([m]+[nested_recall_at_k(G,P,K) for K in(1,2,3,None)]+[r['hr_at_1'],r['hr_at_5'],r['hr_at_10']])
    h=u=mx=own=0
    for g,p in zip(G,P):
        al=set(t for y in p for t in rest(y))
        for x in g:
            if len(x)<2: continue
            h+=max([len(set(x[1:])&set(rest(y))) for y in p],default=0); u+=len(set(x[1:])&al); mx+=any(x[0] in y for y in p); own+=any(x[0]==max(y,key=len) for y in p)
    B.append([m,h,h/661,u,mx,mx/473,own])
    tp=fp=fn=0
    for g,p in zip(G,P):
        a={t for x in g for t in x[1:]}; b={t for y in p for t in rest(y)}; tp+=len(a&b); fp+=len(b-a); fn+=len(a-b)
    C.append([m,tp,fp,fn,tp/(tp+fp) if tp+fp else 0,tp/(tp+fn),2*tp/(2*tp+fp+fn)])
def tab(h,R,fm): return ['| '+' | '.join(h)+' |','|'+'---|'*len(h)]+['| '+' | '.join(x if i==0 else format(x,fm[i-1]) for i,x in enumerate(r))+' |' for r in R]
rk=lambda c:{r[0]:1+sum(q[c]>r[c]+1e-12 for q in A) for r in A}
a,b=rk(3),rk(7); X=sorted(([m,b[m],a[m],b[m]-a[m]] for m in a),key=lambda r:r[2])
o=['# JF-TE: trial metrics (scoring and tables unchanged)','','## A. Nested-term recall by group','','473 gold groups with nested terms in 133 of 254 documents, 661 nested terms; upper bound R@1/2/3 = .845/.960/.991.','']
o+=tab(['key','nested R@1','nested R@2','nested R@3','nested R, no cut','HR@1','HR@5','HR@10'],A,['.4f']*7)
o+=['','Nested hits: per gold group the best single predicted group (as in the metric, no cut); "in any group" pools the predicted groups of the document. Maximal term found: it is among the terms of some predicted group.','']+tab(['key','nested hits of 661','share','hits in any group','maximal terms found of 473','share','of these as the longest term of a group'],B,['d','.1%','d','d','.1%','d'])
o+=['','## B. Nested terms per document, micro over 254 documents','']+tab(['key','TP','FP','FN','P','R','F1'],C,['d','d','d','.4f','.4f','.4f'])
o+=['','## C. Rank, HR@10 against nested R@3','']+tab(['key','rank HR@10','rank nested R@3','change'],X,['d','d','+d'])
o+=['',open(F+'te_trials.md').read().replace('# JF-TE trial calculations (scoring and tables unchanged)','# Earlier trials')]
open(F+'te_report.md','w').write('\n'.join(o)); print('\n'.join(o[:o.index('# Earlier trials')] if '# Earlier trials' in o else o[:-1]))
