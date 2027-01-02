"""metrics_all.md and manifest.json of a run: all metrics of the paper's table. Accuracy and Macro-F1 are computed here from the stored predictions, independently of jp_utils, and must equal results.json."""
import json,os,random,sys
D=os.environ['EBISU_ROOT']+'/'; F=D+'results/'+(sys.argv[1] if len(sys.argv)>1 else 'full-rec-1')+'/'
R=lambda f:[json.loads(l) for l in open(f)]
ICR=['+2','+1','0','-1','-2']; KAI=['mitsubishi','mitsui','sumitomo','fuyo','sanwa','dkb','other']
def macro(g,p,L): return sum(2*sum(a==b==l for a,b in zip(g,p))/(g.count(l)+p.count(l)) for l in L)/len(L)  # an invalid prediction is a miss of its gold label, no class of its own
def mae(g,p): return sum(abs(int(a)-int(b)) if b in ICR else max(abs(int(a)-int(l)) for l in ICR) for a,b in zip(g,p))/len(g)  # JF-ICR; no label: the largest error possible for the gold label
LONG={'reason':'Trained at 2,048 tokens (config seq_length 2048); 283 of the 284 JF-KAI prompts are longer (2,027 to 8,687 tokens). Longer inputs rely on the dynamic NTK and LogN attention of the model code, which vLLM does not implement for this architecture.',
      'stored_output':'With vLLM 0.11.0 the output breaks down with the prompt length. It is not a measure of the models and in no table.'}
NA={'qwen-14b':{**LONG,'stored_in':'qwen-14b/kai_vllm_invalid/; raw answers also in qwen-14b/responses.jsonl'},
    'nekomata-14b':{**LONG,'stored_in':'nekomata-14b/kai_vllm_invalid/; raw answers also in nekomata-14b/responses.jsonl'},
    'nekomata-14b-qfin':{**LONG,'stored_in':'nekomata-14b-qfin/kai_vllm_invalid/ (run record and log); 95 raw answers in nekomata-14b-qfin/responses.jsonl'},
    'finma-7b':{'reason':'Context of 2,048 tokens: all 284 JF-KAI prompts are longer. Inputs are never cut.'},
    'stablelm-7b':{'reason':'Context of 4,096 tokens: 245 of the 284 JF-KAI prompts are longer, 270 with the 512 output tokens. Inputs are never cut.'}}
r176=[]; n_icr=None; more=[]; moreK=[]
NOTE='The requests were sent at the revisions in datasets_of_the_25_runs and are scored at those in datasets_for_new_runs. Id, prompt and gold answer of every scored row are the same in both, except for JF-ICR id 176: it was sent with the text of the scoring revision and has a run record of its own (runs_of_JFICR_gen_id_176). Stored answers to rows that are not in the datasets are not scored.'
S={(r['key'],r['task']):r for r in json.load(open(F+'summary.json'))}
out=['Macro-F1: mean of the F1 of the labels that occur in the gold answers (ICR 5, KAI 7); an invalid answer is a miss of its gold label. KAI is scored without regard to case. TE max-F1, P, R: maximal terms, deduplicated within each document, TP/FP/FN summed over the 254 documents (24 with an empty gold answer count; their predictions are FP); TE nested: nested terms after a one-to-one matching of gold and predicted groups ; R@K and R no cut are means over the 133 documents with gold nested terms, P, R and F1 are micro over the 254 documents; counts and tie checks are in te_nested.md. Columns marked old are for comparison only: pooled F1 (terms of all documents deduplicated together) and HR@K.','',
     '| key | ICR Acc | ICR Macro-F1 | ICR Macro-F1 without the label -2 (4 labels) | TE max-F1 | TE max-P | TE max-R | TE nested R@1 | TE nested R@2 | TE nested R@3 | TE nested R, no cut | TE nested P | TE nested R (micro) | TE nested F1 | TE max-F1 old (pooled) | TE HR@1 old | TE HR@5 old | TE HR@10 old | KAI Acc | KAI Macro-F1 | KAI invalid |','|'+'---|'*21]
man=[]; idsK=None
for l in open(D+'FinBen/scripts/jp_vllm/models.tsv'):
    if l.startswith('#'): continue
    m=l.split('\t')[0]; s=R(F+m+'/samples_JFICR_gen.jsonl'); assert n_icr in (None,len(s)),m; n_icr=len(s); q=json.load(open(F+m+'/results.json'))['results']
    if os.path.exists(F+m+'/run_icr176.json'): r176.append(json.load(open(F+m+'/run_icr176.json')))
    idsI=[x['id'] for x in s]; ig=[x['gold'] for x in s]; g=[x['gold'] for x in s]; p=[x['prediction'] for x in s]
    a=macro(g,p,ICR); t=S[m,'JFTE']; e=q['JFICR_gen']; assert max(abs(e['exact_match,score-first']-sum(x==y for x,y in zip(g,p))/n_icr),abs(e['macro_f1,score-first']-a),abs(e['macro_f1_4labels,score-first']-macro(g,p,ICR[:4])))<1e-9,m; more.append((m,mae(g,p),*(macro(g,p,[l]) for l in ICR),sum(x not in ICR for x in p))); k='n/a | n/a | n/a'
    if (m,'JFKAI_gen') in S:
        s=R(F+m+'/samples_JFKAI_gen.jsonl'); kg=[x['gold'] for x in s]; kp=[x['prediction'] for x in s]
        assert len(s)==len(kg) and all(x in KAI+['[invalid]'] for x in kp) and max(abs(sum(x==y for x,y in zip(kg,kp))/len(kg)-q['JFKAI_gen']['exact_match,score-first']),abs(macro(kg,kp,KAI)-q['JFKAI_gen']['macro_f1,score-first']))<1e-9
        idk=[str(x['id']) for x in s]; assert idsK in (None,idk),m; idsK=idk; moreK.append((m,*(macro(kg,kp,[l]) for l in KAI),kp.count('[invalid]')))
        k=f"{S[m,'JFKAI_gen']['accuracy']:.4f} | {macro(kg,kp,KAI):.4f} | {kp.count('[invalid]')}"
    out.append(f"| {m} | {S[m,'JFICR_gen']['accuracy']:.4f} | {a:.4f} | {macro(g,p,ICR[:4]):.4f} | {t['max_f1']:.4f} | {t['max_p']:.4f} | {t['max_r']:.4f} | {t['nested_r_at_1']:.4f} | {t['nested_r_at_2']:.4f} | {t['nested_r_at_3']:.4f} | {t['nested_r_all']:.4f} | {t['nested_precision']:.4f} | {t['nested_recall']:.4f} | {t['nested_f1']:.4f} | {t['max_f1_pooled_old']:.4f} | {t['hr_at_1']:.4f} | {t['hr_at_5']:.4f} | {t['hr_at_10']:.4f} | {k} |")
    for f,n in (('run.json',None),('run_icr_te.json','JFICR_gen, JFTE'),('kai_limit512/run.json','JFICR_gen, JFTE')):
        if os.path.exists(F+m+'/'+f): man.append({**json.load(open(F+m+'/'+f)),'tasks':n or ('JFKAI_gen' if os.path.exists(F+m+'/run_icr_te.json') or os.path.exists(F+m+'/kai_limit512') else 'all of the model')})
r=random.Random(0)
for name,L,g in(('ICR',ICR,g),('KAI',KAI,kg)):
    c=max(L,key=g.count); d=[[r.choice(L) for _ in range(max(idsI)+1 if name=='ICR' else len(g))] for _ in range(200)]; d=[[q[i] for i in idsI] if name=='ICR' else q for q in d]; A=lambda p:sum(x==y for x,y in zip(g,p))/len(g)
    out+=['',f"{name} baselines: always {c}: Acc {A([c]*len(g)):.4f}, Macro-F1 {macro(g,[c]*len(g),L):.4f}; uniform random, mean of 200 draws: Acc {sum(map(A,d))/200:.4f}, Macro-F1 {sum(macro(g,p,L) for p in d)/200:.4f}"]
dist={l:ig.count(l) for l in ICR}; assert sum(dist.values())==n_icr
out+=['','## JF-ICR, scored rows','',f'{n_icr} rows, labels: '+', '.join(f'{l} {n}' for l,n in dist.items())+'. The label -2 is one row (id 87), yet a fifth of the Macro-F1 over 5 labels; the 4-label column is the mean F1 of +2, +1, 0 and -1 on the same rows. Always +1: '+f"4-label Macro-F1 {macro(ig,['+1']*n_icr,ICR[:4]):.4f}, MAE {mae(ig,['+1']*n_icr):.4f}.",'','MAE: mean absolute distance between the predicted and the gold label; an answer without a label counts as the largest error possible for its gold label.','','| key | ICR MAE | F1 +2 | F1 +1 | F1 0 | F1 -1 | F1 -2 | no label |','|'+'---|'*8]+['| '+' | '.join([x[0]]+[f'{v:.4f}' for v in x[1:7]]+[str(x[7])])+' |' for x in more]
kd={l:kg.count(l) for l in KAI}; assert sum(kd.values())==len(kg)
out+=['','## JF-KAI, scored rows','',f'{len(kg)} rows, labels: '+', '.join(f'{l} {n}' for l,n in kd.items())+'.','','| key | '+' | '.join('F1 '+l for l in KAI)+' | no label |','|'+'---|'*9]+['| '+' | '.join([x[0]]+[f'{v:.4f}' for v in x[1:8]]+[str(x[8])])+' |' for x in moreK]
out+=['','## JF-KAI n/a','','Paths are relative to this folder.','']
for m,n in NA.items():
    assert (m,'JFKAI_gen') not in S
    out.append(f"- **{m}**: "+' '.join([n['reason']]+([f"{n['stored_output']} Stored in: {n['stored_in']}."] if 'stored_in' in n else [])))
open(F+'metrics_all.md','w').write('\n'.join(out)+'\n'); json.dump({'datasets_note':NOTE,'datasets_of_the_25_runs':json.load(open(F+'datasets_25_runs.json')),'datasets_for_new_runs':json.load(open(F+'datasets.json')),'JFKAI_gen_not_available':NA,'runs':man,'runs_of_JFICR_gen_id_176':r176},open(F+'manifest.json','w'),indent=1,ensure_ascii=False)
print('\n'.join(out)); print(len(man),'runs in manifest')
