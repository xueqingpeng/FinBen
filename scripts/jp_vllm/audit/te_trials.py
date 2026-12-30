"""Read-only what-if calculations for JF-TE from the stored answers; parsing and normalisation are those of jp_utils.py. Writes te_trials.md only."""
import os,json,sys
D=os.environ['EBISU_ROOT']+'/'; F=D+'results/full-rec-1/'; sys.path.insert(0,D+'FinBen/tasks/jp')
import jp_utils as J
S={r['key']:r for r in json.load(open(F+'summary.json')) if r['task']=='JFTE'}
P=J._parse_term_structure; N=J._normalize_term_text; mean=lambda v:sum(v)/len(v) if v else 0.0
f1=lambda tp,fp,fn:2*tp/(2*tp+fp+fn) if tp else 0.0
T1=[];T2=[];T3=[]; ids=None
for l in open(D+'FinBen/scripts/jp_vllm/models.tsv'):
    if l.startswith('#'): continue
    m=l.split('\t')[0]; s=[json.loads(x) for x in open(F+m+'/samples_JFTE.jsonl')]; assert len(s)==254
    k=[(x['id'],str(x['gold'])) for x in s]; assert ids in(None,k); ids=k
    g=[P(x['gold']) for x in s]; p=[P(x['answer']) for x in s]
    gm=[set(J._collect_maximal_terms([a],True)) for a in g]; pm=[set(J._collect_maximal_terms([a],False)) for a in p]
    G=set().union(*gm); Q=set().union(*pm); own=set().union(*(a&b for a,b in zip(gm,pm))); hit=G&Q
    cur=f1(len(hit),len(Q-G),len(G-Q)); assert abs(cur-S[m]['max_f1_pooled_old'])<1e-9
    tp=sum(len(a&b) for a,b in zip(gm,pm)); fp=sum(len(b-a) for a,b in zip(gm,pm)); fn=sum(len(a-b) for a,b in zip(gm,pm))
    pr=tp/(tp+fp) if tp+fp else 0; rc=tp/(tp+fn); assert abs(f1(tp,fp,fn)-S[m]['max_f1'])<1e-9  # the official score since 2026-12-29
    d=[f1(len(a&b),len(b-a),len(a-b)) for a,b in zip(gm,pm)]; E=[i for i,a in enumerate(g) if not J._flatten_unique_terms([a])]; assert len(E)==24
    ms=mean([v for i,v in enumerate(d) if i not in E]); me=mean([(1.0 if not pm[i] else 0.0) if i in E else v for i,v in enumerate(d)])
    inst=sum(len((b-a)&G) for a,b in zip(gm,pm))
    T1.append([m,cur,tp and f1(tp,fp,fn),pr,rc,ms,me,len(hit),len(hit-own),len(hit-own)/len(hit) if hit else 0,inst])
    U=set().union(*(pm[i] for i in E)); flat=[J._flatten_unique_terms([a]) for a in p]
    T2.append([m,sum(bool(flat[i]) for i in E),sum(not flat[i] and s[i]['invalid'] for i in E),mean([len(flat[i]) for i in E]),len(U),len(U-G),len(U&G),len((U&G)-own)])
    ng=[];sp={5:[],10:[]};first=[0,0,0]
    for i,a in enumerate(p):
        ng.append(len(a)); src={}
        for j,grp in enumerate(a):
            for t in grp:
                if N(t): src.setdefault(N(t),j)
        assert list(src)==flat[i]
        if not flat[i]: continue
        for K in sp: sp[K].append(len({src[t] for t in flat[i][:K]}))
        if i not in E:
            t=flat[i][0]; first[0 if t in gm[i] else 1 if t in J._flatten_unique_terms([g[i]]) else 2]+=1
    n=sum(first); T3.append([m,mean(ng),mean([len(x) for x in flat]),len(sp[5]),mean(sp[5]),mean(sp[10]),n]+[v/n if n else 0 for v in first])
def tab(h,R,fm): return ['| '+' | '.join(h)+' |','|'+'---|'*len(h)]+['| '+' | '.join(x if i==0 else format(x,fm[i-1]) for i,x in enumerate(r))+' |' for r in R]
o=['# JF-TE trial calculations (scoring and tables unchanged)','','## 1. max-F1 per document','']
o+=tab(['key','F1 pooled (old)','F1 micro per doc (official)','P','R','F1 macro, 230 docs','F1 macro, 254 docs (empty/empty = 1)','hits pooled','of these only across documents','share','predictions per doc that are gold only elsewhere'],T1,['.4f']*6+['d','d','.1%','d'])
rk=lambda c:{r[0]:i+1 for i,r in enumerate(sorted(T1,key=lambda r:-r[c]))}
r0,r1,r2,r3=rk(1),rk(2),rk(5),rk(6)
o+=['','Rank: pooled / micro / macro 230 / macro 254','']+tab(['key','pooled','micro','macro230','macro254'],[[m,r0[m],r1[m],r2[m],r3[m]] for m in sorted(r0,key=r0.get)],['d']*4)
for n,c in(('micro',2),('macro230',5),('macro254',6)): 
    a,b=[r[1] for r in T1],[r[c] for r in T1]; con=sum((a[i]-a[j])*(b[i]-b[j])>0 for i in range(25) for j in range(i)); o.append(f"\n{n}: {sum(rk(c)[m]!=r0[m] for m in r0)} of 25 positions differ; {300-con} of 300 model pairs in another order")
o+=['','## 2. The 24 documents with an empty gold answer','']+tab(['key','docs with terms','empty because unparseable','distinct terms per doc','distinct maximal terms','false positives (pooled)','hits (pooled)','hits not earned in an own document'],T2,['d','d','.2f','d','d','d','d'])
o+=['','## 3. What the first K terms are','']+tab(['key','groups per doc','distinct terms per doc','docs with terms','groups in first 5','groups in first 10','docs with gold and prediction','1st = gold maximal','1st = gold nested only','1st = not gold'],T3,['.2f','.2f','d','.2f','.2f','d','.1%','.1%','.1%'])
gn=[set(J._flatten_unique_terms([a]))-b for a,b in zip([P(x['gold']) for x in s],gm)]; both=sum(len({N(t) for q in a for t in q[1:]}&b) for a,b in zip(g,gm))
o+=['',f"Gold: {sum(map(len,gm))} maximal terms summed over documents, {len(G)} distinct in the pool; {sum(map(len,gn))} nested-only terms; {both} terms are maximal in one group and nested in another of the same document (counted as maximal)."]
open(F+'te_trials.md','w').write('\n'.join(o)+'\n'); print('\n'.join(o))
