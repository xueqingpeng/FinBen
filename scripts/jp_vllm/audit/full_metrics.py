"""metrics_all.md and manifest.json of a run: all metrics of the paper's table. Accuracy and Macro-F1 are computed here from the stored predictions, independently of jp_utils, and must equal results.json."""
import json,os,random,sys
D=os.environ['EBISU_ROOT']+'/'; F=D+'results/'+(sys.argv[1] if len(sys.argv)>1 else 'full-rec-1')+'/'
R=lambda f:[json.loads(l) for l in open(f)]
ICR=['+2','+1','0','-1','-2']; KAI=['mitsubishi','mitsui','sumitomo','fuyo','sanwa','dkb','other']
def macro(g,p,L): return sum(2*sum(a==b==l for a,b in zip(g,p))/(g.count(l)+p.count(l)) for l in L)/len(L)  # an invalid prediction is a miss of its gold label, no class of its own
LONG={'reason':'Trained at 2,048 tokens (config seq_length 2048); 284 of the 285 JF-KAI prompts are longer (2,027 to 8,687 tokens). Longer inputs rely on the dynamic NTK and LogN attention of the model code, which vLLM does not implement for this architecture. User decision of 2026-12-29: stays n/a, no rerun with transformers.',
      'unusable_attempt':'2026-12-29, SLURM job 39211147, vLLM 0.11.0, one B200: output breaks down with the prompt length (Qwen-14B: all 123 rows from 4,000 tokens on invalid). Not a measure of the models, not in any table.'}
NA={'qwen-14b':{**LONG,'stored_in':'qwen-14b/kai_vllm_invalid/ (285 rows); raw answers also in qwen-14b/responses.jsonl'},
    'nekomata-14b':{**LONG,'stored_in':'nekomata-14b/kai_vllm_invalid/ (285 rows); raw answers also in nekomata-14b/responses.jsonl'},
    'nekomata-14b-qfin':{**LONG,'stored_in':'nekomata-14b-qfin/kai_vllm_invalid/ (run record and log only: cancelled after 95 answers, which are in nekomata-14b-qfin/responses.jsonl)'},
    'finma-7b':{'reason':'Context of 2,048 tokens: all 285 JF-KAI prompts are longer. Inputs are never cut.'},
    'stablelm-7b':{'reason':'Context of 4,096 tokens: 246 of the 285 JF-KAI prompts are longer, 271 with the 512 output tokens. Inputs are never cut.'}}
EX={'129':'same company response as id 100 (identical without whitespace), and its label -2 does not fit how the data labels such answers; user decision of 2026-12-30: 129 is left out, 100 stays with +2. Deleted on Hugging Face on 2026-12-30.'}; old303=[]
NOTE='The 25 runs of December 2026 used the revisions in datasets_of_the_25_runs. Models added later use datasets_for_new_runs (main on 2026-12-30, after the renaming to jp-icr, jp-te, jp-kai). Checked on 2026-12-30: id, prompt and gold answer of every scored row are the same in both (302 / 254 / 285 rows); the differences are JF-ICR id 129, which the 25 runs answered but which is not scored, and JF-ICR id 176, whose question and response were swapped until 2026-12-30: this row alone was rerun with the corrected text and the settings of each run (runs_of_JFICR_gen_id_176); the state before is in icr_176_before_fix/.'
S={(r['key'],r['task']):r for r in json.load(open(F+'summary.json'))}
out=['Macro-F1: mean of the F1 of the labels that occur in the gold answers (ICR 5, KAI 7); an invalid answer is a miss of its gold label. KAI is scored without regard to case. TE max-F1, P, R: maximal terms, deduplicated within each document, TP/FP/FN summed over the 254 documents (24 with an empty gold answer count; their predictions are FP); TE nested: nested terms after a one-to-one matching of gold and predicted groups (official since 2026-12-30, replaces HR@K); R@K and R no cut are means over the 133 documents with gold nested terms, P, R and F1 are micro over the 254 documents; counts, changes and tie checks are in te_nested.md. Columns marked old are for comparison only: pooled F1 (terms of all documents deduplicated together) and HR@K.','',
     '| key | ICR Acc | ICR Macro-F1 | ICR Macro-F1 without the label -2 (4 labels) | TE max-F1 | TE max-P | TE max-R | TE nested R@1 | TE nested R@2 | TE nested R@3 | TE nested R, no cut | TE nested P | TE nested R (micro) | TE nested F1 | TE max-F1 old (pooled) | TE HR@1 old | TE HR@5 old | TE HR@10 old | KAI Acc | KAI Macro-F1 | KAI invalid |','|'+'---|'*21]
man=[]
for l in open(D+'FinBen/scripts/jp_vllm/models.tsv'):
    if l.startswith('#'): continue
    m=l.split('\t')[0]; s=R(F+m+'/samples_JFICR_gen.jsonl'); assert len(s)==302; q=json.load(open(F+m+'/results.json'))['results']
    if os.path.exists(F+'icr_176_before_fix/'+m):  # the 25 runs from before id 129 was deleted on Hugging Face
        s3=R(F+'icr_176_before_fix/'+m+'/samples_JFICR_gen.jsonl'); ids303=[str(x['id']) for x in s3]; G3=[x['gold'] for x in s3]; P3=[x['prediction'] for x in s3]; old303.append((m,sum(x==y for x,y in zip(G3,P3))/303,macro(G3,P3,ICR)))
    ig=[x['gold'] for x in s]; g=[x['gold'] for x in s]; p=[x['prediction'] for x in s]
    a=macro(g,p,ICR); t=S[m,'JFTE']; e=q['JFICR_gen']; assert max(abs(e['exact_match,score-first']-sum(x==y for x,y in zip(g,p))/302),abs(e['macro_f1,score-first']-a),abs(e['macro_f1_4labels,score-first']-macro(g,p,ICR[:4])))<1e-9,m; k='n/a | n/a | n/a'
    if (m,'JFKAI_gen') in S:
        s=R(F+m+'/samples_JFKAI_gen.jsonl'); kg=[x['gold'] for x in s]; kp=[x['prediction'] for x in s]
        assert len(s)==285 and all(x in KAI+['[invalid]'] for x in kp) and max(abs(sum(x==y for x,y in zip(kg,kp))/285-q['JFKAI_gen']['exact_match,score-first']),abs(macro(kg,kp,KAI)-q['JFKAI_gen']['macro_f1,score-first']))<1e-9
        k=f"{S[m,'JFKAI_gen']['accuracy']:.4f} | {macro(kg,kp,KAI):.4f} | {kp.count('[invalid]')}"
    out.append(f"| {m} | {S[m,'JFICR_gen']['accuracy']:.4f} | {a:.4f} | {macro(g,p,ICR[:4]):.4f} | {t['max_f1']:.4f} | {t['max_p']:.4f} | {t['max_r']:.4f} | {t['nested_r_at_1']:.4f} | {t['nested_r_at_2']:.4f} | {t['nested_r_at_3']:.4f} | {t['nested_r_all']:.4f} | {t['nested_precision']:.4f} | {t['nested_recall']:.4f} | {t['nested_f1']:.4f} | {t['max_f1_pooled_old']:.4f} | {t['hr_at_1']:.4f} | {t['hr_at_5']:.4f} | {t['hr_at_10']:.4f} | {k} |")
    for f,n in (('run.json',None),('run_icr_te.json','JFICR_gen, JFTE'),('kai_limit512/run.json','JFICR_gen, JFTE')):
        if os.path.exists(F+m+'/'+f): man.append({**json.load(open(F+m+'/'+f)),'tasks':n or ('JFKAI_gen' if os.path.exists(F+m+'/run_icr_te.json') or os.path.exists(F+m+'/kai_limit512') else 'all of the model')})
r=random.Random(0)
for name,L,g in(('ICR',ICR,g),('KAI',KAI,kg)):
    c=max(L,key=g.count); d=[[r.choice(L) for _ in range(303 if name=='ICR' else len(g))] for _ in range(200)]; d=[[y for i,y in zip(ids303,q) if i not in EX] if name=='ICR' else q for q in d]; A=lambda p:sum(x==y for x,y in zip(g,p))/len(g)
    out+=['',f"{name} baselines: always {c}: Acc {A([c]*len(g)):.4f}, Macro-F1 {macro(g,[c]*len(g),L):.4f}; uniform random, mean of 200 draws: Acc {sum(map(A,d))/200:.4f}, Macro-F1 {sum(macro(g,p,L) for p in d)/200:.4f}"]
dist={l:ig.count(l) for l in ICR}; assert sum(dist.values())==302
out+=['','## JF-ICR, scored rows','','302 rows, labels: '+', '.join(f'{l} {n}' for l,n in dist.items())+'. The label -2 is one row (id 87), yet a fifth of the Macro-F1 over 5 labels; id 176 is scored on its corrected text (rerun of that row on 2026-12-30); the 4-label column is the mean F1 of +2, +1, 0 and -1 on the same 302 rows. Always +1: '+f"4-label Macro-F1 {macro(ig,['+1']*302,ICR[:4]):.4f}."]
out+=['','## JF-ICR, old: all 303 rows, before the correction of id 176 (for comparison only)','','Not in the table above: '+'; '.join(f'id {i} ({w})' for i,w in EX.items()),'','| key | ICR Acc old | ICR Macro-F1 old |','|---|---|---|']+[f'| {m} | {a:.4f} | {f:.4f} |' for m,a,f in old303]+[f"\nAlways +1 on the 303 rows: Acc {G3.count('+1')/303:.4f}, Macro-F1 {macro(G3,['+1']*303,ICR):.4f}"]
out+=['','## JF-KAI n/a','','Paths are relative to this folder.','']
for m,n in NA.items():
    assert (m,'JFKAI_gen') not in S
    out.append(f"- **{m}**: "+' '.join([n['reason']]+([f"Unusable attempt: {n['unusable_attempt']} Stored in: {n['stored_in']}."] if 'stored_in' in n else [])))
open(F+'metrics_all.md','w').write('\n'.join(out)+'\n'); json.dump({'datasets_note':NOTE,'datasets_of_the_25_runs':json.load(open(F+'datasets_25_runs.json')),'datasets_for_new_runs':json.load(open(F+'datasets.json')),'JFICR_gen_rows_not_scored':EX,'JFKAI_gen_not_available':NA,'runs':man,'runs_of_JFICR_gen_id_176':[json.load(open(F+m+'/run_icr176.json')) for m,_,_ in old303]},open(F+'manifest.json','w'),indent=1,ensure_ascii=False)
print('\n'.join(out)); print(len(man),'runs in manifest')
