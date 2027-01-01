"""Final audit of full-rec-1: every number from the stored requests, answers and run records. Writes audit_parts/{A,B,D,E,F}.md. Runs in the finlm_eval environment (network: reads the public datasets)."""
import ast,collections,datetime,hashlib,json,math,os,random,re,sys
D=os.environ['EBISU_ROOT']+'/'; F=D+'results/full-rec-1/'; O=F+'audit_parts/'; os.makedirs(O,exist_ok=True); sys.path.insert(0,D+'FinBen/tasks/jp')
import jp_utils as U
def grab(path,names):
    s=open(path).read(); return '\n'.join(ast.get_source_segment(s,n) for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name in names)
def hungarian(w):   # exact maximum-weight assignment on integers (rows <= columns), independent of scipy
    n,m=len(w),len(w[0]); u=[0]*(n+1); v=[0]*(m+1); p=[0]*(m+1); way=[0]*(m+1)
    for i in range(1,n+1):
        p[0]=i; j0=0; mn=[None]*(m+1); us=[False]*(m+1)
        while True:
            us[j0]=True; i0=p[j0]; dl=None; j1=0
            for j in range(1,m+1):
                if not us[j]:
                    c=-w[i0-1][j-1]-u[i0]-v[j]
                    if mn[j] is None or c<mn[j]: mn[j]=c; way[j]=j0
                    if dl is None or mn[j]<dl: dl=mn[j]; j1=j
            for j in range(m+1):
                if us[j]: u[p[j]]+=dl; v[j]-=dl
                elif j: mn[j]-=dl
            j0=j1
            if p[j0]==0: break
        while j0: p[j0]=p[way[j0]]; j0=way[j0]
    return [(p[j]-1,j-1) for j in range(1,m+1) if p[j]]
def nested(gr,pr):   # own version of one document: (recalls or None, TP, FP, FN); the matching of jp_utils must be valid and reach the exact optimum
    g=[y for x in U._parse_term_structure(gr) if (y:=list(dict.fromkeys(n for t in x if (n:=norm(t)))))]; q=[y for x in U._parse_term_structure(pr) if (y:=list(dict.fromkeys(n for t in x if (n:=norm(t)))))]
    top=lambda y:next(t for t in y if len(t)==max(map(len,y))); g.sort(key=lambda y:(y[0],tuple(y))); q.sort(key=lambda y:(top(y),tuple(y))); gs,qs,mt=U._match_groups(U._term_groups(gr),U._term_groups(pr)); assert (gs,qs)==(g,q) and len(set(mt.values()))==len(mt)
    if g and q:
        un=[[len(set(a)|set(b)) for b in q] for a in g]; lc=math.lcm(*(x for r in un for x in r)); big=len(g)+1; W=[[len(set(a)&set(b))*(lc//un[i][k])*big+(a[0]==top(b)) for k,b in enumerate(q)] for i,a in enumerate(g)]
        best=sum(W[i][k] for i,k in hungarian(W)) if len(g)<=len(q) else sum(W[k][i] for i,k in hungarian([list(r) for r in zip(*W)])); assert sum(W[i][k] for i,k in mt.items())==best,'matching is not the optimum'
    tp=fp=fn=0; rs=[]
    for i,a in enumerate(g):
        b=[t for t in q[mt[i]] if t!=top(q[mt[i]])] if i in mt else []; h=[t in a[1:] for t in b]; tp+=sum(h); fp+=len(h)-sum(h); fn+=len(a)-1-sum(h)
        if len(a)>1: rs.append([sum(h[:K])/(len(a)-1) for K in (1,2,3,len(h))])
    fp+=sum(len(b)-1 for k,b in enumerate(q) if k not in mt.values()); return ([sum(c)/len(rs) for c in zip(*rs)] if rs else None),tp,fp,fn
J=lambda f:[json.loads(l) for l in open(f)]
tab=lambda h,R:'\n'.join(['| '+' | '.join(h)+' |','|'+'---|'*len(h)]+['| '+' | '.join(map(str,r))+' |' for r in R])+'\n'
w=lambda n,s:open(O+n+'.md','w').write(s)
MODELS=[l.rstrip('\n').split('\t') for l in open(D+'FinBen/scripts/jp_vllm/models.tsv') if l[0]!='#']; assert len(MODELS)==25
T=['JFICR_gen','JFTE','JFKAI_gen']; N={}; ICR=['+2','+1','0','-1','-2']; KAI=['mitsubishi','mitsui','sumitomo','fuyo','sanwa','dkb','other']
SRC={'JFICR_gen':'TheFinAI/jp-icr','JFTE':'TheFinAI/jp-te','JFKAI_gen':'TheFinAI/jp-kai'}   # main, compared row by row with what was sent and scored
from huggingface_hub import HfApi
from datasets import load_dataset
ON={}; SHA={}
for t,p in SRC.items():
    SHA[t]=HfApi().dataset_info(p).sha; rows=[x for v in load_dataset(p,'default',revision=SHA[t]).values() for x in v]; ON[t]={x['id']:x for x in rows}; N[t]=len(rows); assert len(ON[t])==N[t],(t,SHA[t],len(rows))
def f1s(g,p,L): return [2*sum(a==b==l for a,b in zip(g,p))/((g.count(l)+p.count(l)) or 1) for l in L]
MF=lambda g,p,L:sum(f1s(g,p,L))/len(L)
norm=lambda t:re.sub(r'\s+','',str(t))
def maxi(raw,gold):   # own version of the maximal terms of one document
    o=[]
    for g in U._parse_term_structure(raw):
        n=[norm(t) for t in g]; c=n[0] if gold else max(n,key=len)
        if c: o.append(c)
    return set(o)
def flat(raw): return list(dict.fromkeys(n for g in U._parse_term_structure(raw) for t in g if (n:=norm(t))))
cells=lambda f,pre='| ':{(c:=[x.strip() for x in l.strip().strip('|').split('|')])[0]:c[1:] for l in f if l.startswith(pre) and not l.startswith('| key') and l.count('|')>3}
A1=[];A2=[];B=[];DI=[];DT=[];DN=[];DK=[];EE=[];FI=[];FK=[];FT=[];FN=[];MA={};bad=[]
main=cells(open(F+'metrics_all.md').read().split('ICR baselines')[0].splitlines()); rn=cells(open(F+'te_nested.md').read().split('## Changes')[0].splitlines())
before=dict(l.split()[::-1] for l in open(F+'icr_176_before_fix/sha256_before.txt'))
sha=lambda f:hashlib.sha256(open(f,'rb').read()).hexdigest()
def chk(c,m):
    if not c: bad.append(m)
    return 'yes' if c else 'NO'
for c in MODELS:
    k,repo,rev,parser,_,prompt,gpus,ln,env=c[0],c[3],c[4],c[5],c[6],c[7],c[8],c[9],c[10]; d=F+k+'/'
    runs={'JFKAI_gen':json.load(open(d+'run.json'))}; alt=next((d+f for f in ('run_icr_te.json','kai_limit512/run.json') if os.path.exists(d+f)),d+'run.json'); runs['JFICR_gen']=runs['JFTE']=json.load(open(alt)); runs['176']=json.load(open(d+'run_icr176.json'))
    R=J(d+'responses.jsonl'); by=collections.defaultdict(list)
    for r in R: by[r['payload']['messages'][0]['content']].append(r)
    S={t:J(d+f'samples_{t}.jsonl') for t in T if os.path.exists(d+f'samples_{t}.jsonl')}; raw=len(S['JFICR_gen'])
    lim={};days={};pay=collections.Counter();used=0;think=parser!='-'
    for t in T:
        if t not in S: B.append([k,t[2:].replace('_gen','')]+['n/a']*12); continue
        s=S[t]; ids=[x['id'] for x in s]; q=ON[t]; mism=[x['id'] for x in s if x['query']!=q[x['id']]['query']]; gm=[x['id'] for x in s if x['gold']!=q[x['id']]['answer']]
        long=red=dup=0; L=collections.Counter(); ts=[]; sent=0
        for x in s:
            z=by.get(x['query'],[])
            if x['finish_reason']=='prompt_too_long': long+=1; assert not z and x['answer']==''; continue
            z=[r for r in z if r['response']['choices'][0]['finish_reason']==x['finish_reason'] and r['response']['usage']['completion_tokens']==x['completion_tokens'] and ((r['response']['choices'][0]['message'].get('content') or '').endswith(x['answer']) or x['untagged'])]
            dup+=len(by[x['query']])-1
            if len(z)<1: bad.append((k,t,x['id'],'answer has no stored response')); continue
            r=z[-1]; p=r['payload']; sent+=p['messages'][-1]['content']==q[x['id']]['query']; used+=1; L[p['max_tokens']]+=1; pay[(p['temperature'],p.get('top_p'),p.get('top_k'),p['seed'],tuple(p['stop']),len(p['messages']),p['messages'][0]['role'],tuple(sorted(set(p)-{'messages','model','max_tokens'})))]+=1
            if not(t=='JFICR_gen' and x['id']==176): ts.append(r['response']['created'])
        top=max(L); red=sum(v for a,v in L.items() if a<top); lim[t]=top; days[t]=[datetime.datetime.fromtimestamp(f(ts)).strftime('%m-%d %H:%M') for f in (min,max)]
        B.append([k,t[2:].replace('_gen',''),len(s),sent,len(s)-long-sent+sum(x['id'] in mism for x in s if x['finish_reason']=='prompt_too_long'),len(gm),long,red,max(x['prompt_tokens'] for x in s if x['finish_reason']!='prompt_too_long'),min(L),sum(x['prompt_tokens']+x['completion_tokens']>2048 for x in s if x['finish_reason']!='prompt_too_long'),sum(x['untagged'] for x in s),sum(x.get('not_bare_label',0) for x in s) if t!='JFTE' else '–',sum(x['stop_reason']=='@@' for x in s)])
        EE.append([k,t[2:].replace('_gen',''),len(ids),chk(len(set(ids))==len(ids)==N[t] and set(ids)==set(q),(k,t,'ids')),chk(not mism and not gm,(k,t,'data')),dup,
                   ('only 176; 129, 177 gone' if t=='JFICR_gen' else 'only 321 gone' if t=='JFKAI_gen' else 'same') if chk((sha(d+f'samples_{t}.jsonl')==before[k+f'/samples_{t}.jsonl']) if t=='JFTE' else (sha(f0:=F+'before_301/'+k+f'/samples_{t}.jsonl')==before[k+f'/samples_{t}.jsonl'] and [x for x in J(f0) if x['id']!=321]==s) if t=='JFKAI_gen' else ((o3:={x['id']:x for x in J(F+'icr_176_before_fix/'+k+'/samples_JFICR_gen.jsonl')}) and {x['id'] for x in s if x!=o3[x['id']]}=={176} and set(o3)-set(ids)=={129,177}),(k,t,'changed'))=='yes' else 'NO'])
    assert len(pay)==1,(k,pay); pp=list(pay)[0]; r0=runs['JFICR_gen']; v=r0['versions']; ren=json.load(open(D+'FinBen/scripts/jp_vllm/audit/render/'+k+'.json')); sc=r0['serve_command']
    jobs='/'.join(dict.fromkeys(runs[t]['job'] for t in T if t in S))+' + '+runs['176']['job']+' (id 176)'
    fl=lambda x:'–' if x is None else x
    A1.append([k,repo,rev,v['vllm']+' / '+v['transformers']+' / '+v['torch'],f"{fl(pp[0])} / {fl(pp[1])} / {fl(pp[2])}",pp[3],' / '.join(str(lim.get(t,'n/a')) for t in T),re.search(r'--max-model-len (\d+)',sc)[1],len(r0['gpu'].splitlines()),jobs,'; '.join(f"{t[2:].replace('_gen','')} {a[0]}–{a[1][6:]}" for t,a in days.items())])
    A2.append([k,'on' if think else 'off (enable_thinking=false)' if prompt=='nothink' else '–',ren['source'],'`'+json.dumps(ren['before'],ensure_ascii=False)[1:-1].replace('|','\\|')+'`','`'+json.dumps(ren['after'].removeprefix('\n'),ensure_ascii=False)[1:-1].replace('|','\\|')+'`',f"{ren['token_counts_equal']}/{ren['checked']}"])
    # D, recomputed
    unf=lambda s:sum(x['truncated'] and x['has_reasoning'] and x['empty_answer'] for x in s) if think else '–'; base=lambda s:[sum(x['empty_answer'] for x in s),sum(x['truncated'] for x in s),unf(s)]
    m=main[k]; s=sorted(S['JFICR_gen'],key=lambda x:x['id']); g=[ON['JFICR_gen'][x['id']]['answer'] for x in s]
    p=[(z[0] if (z:=re.findall(r'([+\-][012]|0)',x['answer'])) else '[invalid]') for x in s]; assert p==[x['prediction'] for x in s],k; odd=sum(x not in ICR+['[invalid]'] for x in p); MA[k,'icr']=(g,p)
    h=sum(a==b for a,b in zip(g,p)); v3=[f'{h/len(g):.4f}',f'{MF(g,p,ICR):.4f}',f'{MF(g,p,ICR[:4]):.4f}']; chk(v3==m[:3],(k,'ICR table',v3,m[:3])); rj=json.load(open(d+'results.json')); e=rj['results']['JFICR_gen']; chk([f'{e[z+",score-first"]:.4f}' for z in ('exact_match','macro_f1','macro_f1_4labels')]==v3 and rj['n-samples']['JFICR_gen']['effective']==len(g),(k,'results.json ICR')); DI.append([k,f'{h}/{len(g)}',*v3,p.count('[invalid]')]+base(s)+([] if not odd else [f'{odd} other']))
    code={'+2':'A','+1':'B','0':'C','-1':'D','-2':'E'}; FI.append((k,''.join(code.get(x,'X') for x in p)))
    s=sorted(S['JFTE'],key=lambda x:x['id']); G=[ON['JFTE'][x['id']]['answer'] for x in s]; P=[x['answer'] for x in s]; tr=[]
    for a,b in zip(G,P): a,b=maxi(a,1),maxi(b,0); tr.append((len(a&b),len(b-a),len(a-b)))
    tp,fp,fn=map(sum,zip(*tr)); pr=tp/(tp+fp) if tp+fp else 0; rc=tp/(tp+fn); f1=2*tp/(2*tp+fp+fn); hr=[]
    for K in (1,5,10): q=[len(set(flat(a))&set(flat(b)[:K]))/len(set(flat(a))) for a,b in zip(G,P) if flat(a)]; hr.append(sum(q)/len(q))
    a,b=set().union(*(maxi(x,1) for x in G)),set().union(*(maxi(x,0) for x in P)); pool=2*len(a&b)/(len(a)+len(b))
    v7=[f'{x:.4f}' for x in (f1,pr,rc,pool,*hr)]; chk(v7==m[3:6]+m[13:17],(k,'TE table',v7,m[3:6]+m[13:17])); u=U.term_max_prf(list(zip(G,P))); chk((u['tp'],u['fp'],u['fn'])==(tp,fp,fn),(k,'TE counts'))
    par=[U._parse_term_structure(x) for x in P]
    DT.append([k,tp,fp,fn,*v7,sum(x['invalid'] for x in s),sum(not y and not x['invalid'] for x,y in zip(s,par)),*base(s)]); FT.append((k,' '.join('/'.join(map(str,x)) for x in tr)))
    nd=[nested(a,b) for a,b in zip(G,P)]; dr_=[z[0] for z in nd if z[0]]; assert len(dr_)==133; q=[f'{sum(c)/133:.4f}' for c in zip(*dr_)]; a,b,e=(sum(z[i] for z in nd) for i in (1,2,3)); assert a+e==661; y=[f'{a/(a+b) if a+b else 0:.4f}',f'{a/661:.4f}',f'{2*a/(2*a+b+e):.4f}']
    chk(q+y==m[6:13],(k,'TE nested table',q+y,m[6:13])); chk([v7[0],*q,str(a),str(b),str(e),*y]==rn[k],(k,'te_nested.md',rn[k])); sr=json.load(open(d+'results.json'))['results']['JFTE']; chk([f"{sr['term_nested,none'][z]:.4f}" for z in ('nested_r_at_1','nested_r_at_2','nested_r_at_3','nested_r_all','nested_precision','nested_recall','nested_f1')]==q+y and f"{sr['term_max_f1,none']:.4f}"==v7[0],(k,'results.json TE')); DN.append([k,v7[0],*q,a,b,e,*y]); FN.append((k,' '.join(f'{z[1]}/{z[2]}/{z[3]}' for z in nd)))
    if 'JFKAI_gen' in S:
        s=sorted(S['JFKAI_gen'],key=lambda x:x['id']); g=[ON['JFKAI_gen'][x['id']]['answer'] for x in s]; p=[(z[0].lower() if (z:=re.findall(r'(?i)\b(mitsubishi|mitsui|sumitomo|fuyo|sanwa|dkb|other)\b',x['answer'])) else '[invalid]') for x in s]; assert p==[x['prediction'] for x in s],k
        h=sum(a==b for a,b in zip(g,p)); v3=[f'{h/len(g):.4f}',f'{MF(g,p,KAI):.4f}']; chk(v3+[str(p.count('[invalid]'))]==m[17:20],(k,'KAI table',v3,m[17:])); e=rj['results']['JFKAI_gen']; chk([f'{e[z+",score-first"]:.4f}' for z in ('exact_match','macro_f1')]==v3,(k,'results.json KAI')); DK.append([k,f'{h}/{len(g)}',*v3,p.count('[invalid]')]+base(s)); MA[k,'kai']=(g,p)
        code=dict(zip(KAI,'misfwdo')); FK.append((k,''.join(code.get(x,'X') for x in p)))
    else: chk(m[17:20]==['n/a']*3,(k,'KAI n/a')); DK.append([k]+['n/a']*7); FK.append((k,'n/a'))
    A1[-1].append(len(R)); A1[-1].append(used); print(k,'done',len(bad),flush=True)
w('A',tab(['key','model','revision','vLLM / transformers / torch','temperature / top_p / top_k','seed','output limit ICR / TE / KAI','context limit','B200 GPUs','SLURM jobs','answers created (EST)'],[r[:11] for r in A1])+'\n'+tab(['key','thinking','chat template from','text before the prompt','text after the prompt','token counts equal to the server\'s'],A2))
j=lambda k,i:' / '.join(str(x[i]) for x in B if x[0]==k)
num=lambda i,ks=None:sum(x[i] for x in B if x[i] not in ('n/a','–') and (ks is None or x[0] in ks)); TH=[c[0] for c in MODELS if c[5]!='-']
w('B',f"Rows whose prompt is not identical to `query`: {num(4)}; whose stored gold answer differs from the dataset: {num(5)}; answers stopped at `@@`: {num(13)}; thinking models, answers without any think tag: {num(11,TH)}.\n\n"+tab(['key','sent, identical to `query`: ICR / TE / KAI','over the context, not sent','output limit lowered to fit (lowest)','longest prompt sent, tokens','answer is more than a bare label: ICR / KAI'],[[k,j(k,3),j(k,6),' / '.join(f'{x[7]} ({x[9]})' if x[7] not in (0,'n/a') else str(x[7]) for x in B if x[0]==k),j(k,8),' / '.join(str(x[12]) for x in B if x[0]==k and x[1]!='TE')] for k in dict.fromkeys(x[0] for x in B)])+'\nRows with prompt + output over 2,048 tokens (training length of these three): '+', '.join(f'{k} {j(k,10)}' for k in ('qwen-14b','nekomata-14b','nekomata-14b-qfin'))+'\n\nMain now: '+', '.join(f'{SRC[t]} {SHA[t]}' for t in T)+'\n')
w('D','### ICR\n'+tab(['key','correct','Acc','Macro-F1 (5)','Macro-F1 (4)','no label','empty','truncated','thinking unfinished'],DI)+'\n### TE maximal terms, and the old metrics\n'+tab(['key','TP','FP','FN','F1','P','R','pooled F1 (old)','HR@1 (old)','HR@5 (old)','HR@10 (old)','no list','empty list','empty','truncated','thinking unfinished'],DT)+'\n### TE nested\n'+tab(['key','max-F1','R@1','R@2','R@3','R no cut','TP','FP','FN','P','R','F1'],DN)+'\n### KAI\n'+tab(['key','correct','Acc','Macro-F1 (7)','no label','empty','truncated','thinking unfinished'],DK))
txt=[]
r=random.Random(0); gi=[ON['JFICR_gen'][i]['answer'] for i in sorted(ON['JFICR_gen'])]; gk=[x['answer'] for x in ON['JFKAI_gen'].values()]
order3=[x['id'] for x in J(F+'icr_176_before_fix/qwen3-base/samples_JFICR_gen.jsonl')]; g0=[ON['JFICR_gen'][i]['answer'] for i in order3 if i in ON['JFICR_gen']]; gk=[x['gold'] for x in J(F+'qwen3-base/samples_JFKAI_gen.jsonl')]
dr=[[y for i,y in zip(order3,[r.choice(ICR) for _ in order3]) if i in ON['JFICR_gen']] for _ in range(200)]; dk=[[r.choice(KAI) for _ in gk] for _ in range(200)]
for nm,g,L,dd in (('ICR',g0,ICR,dr),('KAI',gk,KAI,dk)):
    c=max(L,key=g.count); n=len(g); txt.append(f"{nm}: labels {dict(collections.Counter(g))}; always {c}: {g.count(c)}/{n} Acc {g.count(c)/n:.4f} Macro-F1 {MF(g,[c]*n,L):.4f}"+(f" 4-label {MF(g,[c]*n,L[:4]):.4f}" if nm=='ICR' else '')+f"; random: Acc {sum(sum(a==b for a,b in zip(g,p))/n for p in dd)/200:.4f} Macro-F1 {sum(MF(g,p,L) for p in dd)/200:.4f}"+(f" 4-label {sum(MF(g,p,L[:4]) for p in dd)/200:.4f}" if nm=='ICR' else ''))
cp=U.term_max_prf([(x['answer'],x['answer']) for x in ON['JFTE'].values()]); hb=U.term_hr_old_agg([(x['answer'],x['answer']) for x in ON['JFTE'].values()]); gg=[[norm(t) for t in g] for x in ON['JFTE'].values() for g in U._parse_term_structure(x['answer'])]; txt.append(f"TE, gold copied as the prediction: max-F1 {cp['f1']:.4f} (TP {cp['tp']}, FP {cp['fp']}, FN {cp['fn']}), {hb}; {len(gg)} gold groups, first term not the longest in {sum(len(g[0])<max(map(len,g)) for g in gg)}")
cn=U.term_nested_agg([(x['answer'],x['answer']) for x in ON['JFTE'].values()]); txt.append('TE nested, gold copied as the prediction: '+', '.join(f'{z[7:]} {v:.4f}' if isinstance(v,float) else f'{z[7:]} {v}' for z,v in cn.items())); assert cn['nested_r_all']==cn['nested_f1']==1
txt.append('TE: '+str(sum(len(maxi(x['answer'],1)) for x in ON['JFTE'].values()))+' gold maximal terms, '+str(sum(not flat(x['answer']) for x in ON['JFTE'].values()))+' documents with empty gold')
w('E','Per task ICR / TE / KAI:\n\n'+tab(['key','rows','ids complete, unique, same as online','prompt and gold same as online','further stored answers to the same prompts','against the state before 176','stored answers','used in the tables'],[[r[0]]+[' / '.join(str(x[i]) for x in EE if x[0]==r[0]) for i in range(2,7)]+[r[11],r[12]] for r in A1])+'\n'+'\n'.join(txt)+f'\n\nproblems: {bad or "none"}\n')
cs=lambda s:hashlib.sha256(s.encode()).hexdigest()[:8]
w('F','ids ascending. ICR '+str(sorted(ON['JFICR_gen'])[:3])+'…'+str(sorted(ON['JFICR_gen'])[-1])+', TE '+str(sorted(ON['JFTE'])[:3])+'…'+str(sorted(ON['JFTE'])[-1])+', KAI '+str(sorted(ON['JFKAI_gen'])[:3])+'…'+str(sorted(ON['JFKAI_gen'])[-1])+'\n\n'+'\n'.join(f'### {n}\n```\n'+'\n'.join(f'{k} [{len(s.split()) if n[:2]=="TE" else len(s)}, sha256 {cs(s)}] {s}' for k,s in X)+'\n```' for n,X in (('ICR',FI),('KAI',FK),('TE',FT),('TE nested',FN))))
print('\n'.join(txt)); print('problems:',bad or 'none')
