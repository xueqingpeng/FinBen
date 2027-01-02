"""metrics_all.md of an API run: own computation of every score, which must equal results.json, below the rows of the open models.   tables.py RUN_DIR OPEN_RUN_DIR"""
import ast,collections,json,pathlib,re,sys
H=pathlib.Path(__file__).resolve().parent; sys.path.insert(0,str(H.parents[2]/'tasks/jp')); import jp_utils as U
import math
src=(H.parent/'audit/audit.py').read_text()
for n in ast.parse(src).body:   # the functions of the audit, independent of the harness; audit.py itself runs on import
    if isinstance(n,ast.FunctionDef) and n.name in ('hungarian','nested','maxi','f1s') or isinstance(n,ast.Assign) and getattr(n.targets[0],'id','') in ('norm','MF'): exec(ast.get_source_segment(src,n))
R,O=map(pathlib.Path,sys.argv[1:3]); I=['+2','+1','0','-1','-2']; K=['mitsubishi','mitsui','sumitomo','fuyo','sanwa','dkb','other']; J=lambda f:[json.loads(l) for l in open(f)]
M=[l.split('\t')[0] for l in open(H/'models.tsv') if l[0]!='#']; old=(O/'metrics_all.md').read_text().splitlines(); h=next(i for i,l in enumerate(old) if l.startswith('| key | ICR Acc')); e=next(i for i in range(h,len(old)) if not old[i].startswith('|'))
main=[];more=[];kai=[];fin=[]; f=lambda x:f'{x:.4f}'; row=lambda r:'| '+' | '.join(x if isinstance(x,str) else f(x) if isinstance(x,float) else str(x) for x in r)+' |'
for m in M:
    res=json.loads((R/m/'results.json').read_text())['results']; S={t:J(R/m/f'samples_{t}.jsonl') for t in ('JFICR_gen','JFTE','JFKAI_gen')}; raw={(r['task'],r['id']):r for r in J(R/m/'responses.jsonl')}; assert len(raw)==sum(map(len,S.values()))
    for t,s in S.items():   # same rows, prompts and gold answers as the open models; what was scored is what the model returned
        ref={x['id']:x for x in J(O/f'qwen3-base/samples_{t}.jsonl')}; assert {x['id'] for x in s}==set(ref) and len(s)==len(ref)
        for x in s: r=raw[t,x['id']]; assert (x['gold'],x['query'])==(ref[x['id']]['gold'],ref[x['id']]['query']) and r['payload']['messages']==[{'role':'user','content':x['query']}] and (r['response']['choices'][0]['message'].get('content') or '').split('@@')[0]==x['answer']
        fin.append([m,t,len(s),', '.join(f'{k} {v}' for k,v in collections.Counter(x['finish_reason'] for x in s).items()),sum(x['empty_answer'] for x in s),sum(x['invalid'] for x in s),sum(x['prompt_tokens'] for x in s),sum(x['completion_tokens'] for x in s),max(x['completion_tokens'] for x in s)])
    s=S['JFICR_gen']; g=[x['gold'] for x in s]; p=[z[0] if (z:=re.findall(r'([+\-][012]|0)',x['answer'])) else 'X' for x in s]; acc=lambda g,p:sum(a==b for a,b in zip(g,p))/len(g); i3=[acc(g,p),MF(g,p,I),MF(g,p,I[:4])]
    more.append([m,sum(abs(int(a)-int(b)) if b in I else max(2-int(a),int(a)+2) for a,b in zip(g,p))/len(g),*map(float,f1s(g,p,I)),p.count('X')])
    s=S['JFTE']; P=[(x['gold'],x['answer']) for x in s]; X=[(maxi(a,1),maxi(b,0)) for a,b in P]; tp,fp,fn=sum(len(a&b) for a,b in X),sum(len(b-a) for a,b in X),sum(len(a-b) for a,b in X); N=[nested(a,b) for a,b in P]; d=[z[0] for z in N if z[0]]; a,b,c=(sum(z[i] for z in N) for i in (1,2,3)); hr=U.term_hr_old_agg(P)
    te=[2*tp/(2*tp+fp+fn),tp/(tp+fp),tp/(tp+fn),*(sum(c)/len(d) for c in zip(*d)),a/(a+b),a/(a+c),2*a/(2*a+b+c)]; n=res['JFTE']['term_nested,none']
    s=S['JFKAI_gen']; kg=[x['gold'] for x in s]; kp=[z[0].lower() if (z:=re.findall(r'(?i)\b(mitsubishi|mitsui|sumitomo|fuyo|sanwa|dkb|other)\b',x['answer'])) else 'X' for x in s]; k2=[acc(kg,kp),MF(kg,kp,K)]; kai.append([m,*map(float,f1s(kg,kp,K)),kp.count('X')])
    q,w=res['JFICR_gen'],res['JFKAI_gen']; want=[q['exact_match,score-first'],q['macro_f1,score-first'],q['macro_f1_4labels,score-first'],res['JFTE']['term_max_f1,none'],*(n['nested_'+z] for z in ('r_at_1','r_at_2','r_at_3','r_all','precision','recall','f1')),w['exact_match,score-first'],w['macro_f1,score-first']]
    assert all(abs(x-y)<1e-9 for x,y in zip(i3+te[:1]+te[3:]+k2,want,strict=True)),m
    main.append([m,*i3,*te,U.term_max_f1_pooled_agg(P),*(hr[f'hr_at_{z}'] for z in (1,5,10)),*k2,kp.count('X')]); assert len(main[-1])==old[h].count('|')-1
tab=lambda c,r:[row(c),'|'+'---|'*len(c),*map(row,r),'']
out=['The open models, and gpt-5 and gpt-4o through the router. Metrics and columns as in `'+O.name+'/metrics_all.md`, which also has the baselines.','',*old[h:e],*map(row,main),'','## JF-ICR, gpt-5 and gpt-4o','','MAE: mean distance to the gold label; without a label, the largest possible distance.','',*tab(['key','MAE']+['F1 '+l for l in I]+['no label'],more),'## JF-KAI, gpt-5 and gpt-4o','',*tab(['key']+['F1 '+l for l in K]+['no label'],kai),'## Outputs','',*tab(['key','task','rows','finish reason','empty','no label / no list','input tokens','output tokens','longest output'],fin)]
(R/'metrics_all.md').write_text('\n'.join(out)); print('\n'.join(out[e-h-1:]))
