"""Puts the rerun of JF-ICR id 176 (data corrected on 2026-12-30) into full-rec-1. Checks every model; writes only with --apply, and only if all pass."""
import json,os,shutil,statistics as st,sys
R=os.environ['EBISU_ROOT']+'/results/'; F,N,O=R+'full-rec-1/',R+'full-rec-1-icr176/',R+'full-rec-1/icr_176_before_fix/'
J=lambda f:[json.loads(l) for l in open(f)]
keys=[l.split('\t')[0] for l in open(R+'../FinBen/scripts/jp_vllm/models.tsv') if not l.startswith('#')]
acc,se='exact_match,score-first','exact_match_stderr,score-first'; todo=[]; bad=0
for k in keys:
    try: new=J(N+k+'/samples_JFICR_gen.jsonl')
    except FileNotFoundError: print(k,'not finished'); bad+=1; continue
    old=J(O+k+'/samples_JFICR_gen.jsonl'); o={x['id']:x for x in old}; n={x['id']:x for x in new}
    lo,ln=open(O+'../'+k+'/responses.jsonl').readlines(),open(N+k+'/responses.jsonl').readlines(); extra=[json.loads(l) for l in ln[len(lo):]]
    ro=next(x for x in map(json.loads,lo) if x['payload']['messages'][-1]['content']==o[176]['query']); c=lambda x:{a:b for a,b in x['payload'].items() if a!='messages'}
    a,b=(json.load(open(p)) for p in (F+k+('/run_icr_te.json' if os.path.exists(F+k+'/run_icr_te.json') else '/kai_limit512/run.json' if os.path.exists(F+k+'/kai_limit512/run.json') else '/run.json'),N+k+'/run.json'))
    port=lambda s:' '.join(w for i,w in enumerate(s.split()) if s.split()[i-1]!='--port')
    t={'303 -> 302 rows, only 129 gone':len(old)==303 and len(new)==302 and set(o)-set(n)=={129} and not set(n)-set(o),
       'other 301 rows identical':all(n[i]==o[i] for i in n if i!=176),
       'old cache untouched':ln[:len(lo)]==lo,
       'exactly one request sent, id 176':len(extra)==1 and extra[0]['payload']['messages'][-1]['content']==n[176]['query']!=o[176]['query'],
       'same request settings':len(extra)==1 and c(extra[0])==c(ro) and [m['role'] for m in extra[0]['payload']['messages']]==[m['role'] for m in ro['payload']['messages']],
       'same server command':port(a['serve_command'])==port(b['serve_command']),
       'same model, versions, seed, sampling':all(a[x]==b[x] for x in ('model','model_revision','versions','finlm_eval_commit','gptoss_system_date','decoding','sampling','seed')),
       'same GPU type':a['gpu'].splitlines()[0].split(',')[0]==b['gpu'].splitlines()[0].split(',')[0],
       'gold +2, answer complete':n[176]['gold']==o[176]['gold']=='+2' and n[176]['finish_reason']=='stop'}
    f=[x for x,v in t.items() if not v]; bad+=bool(f)
    print(f"{k:20} {o[176]['prediction']:>9} -> {n[176]['prediction']:9} tokens {n[176]['completion_tokens']:5} {'OK' if not f else 'CHECK: '+'; '.join(f)}")
    todo.append((k,[n[176] if x['id']==176 else x for x in old],ln[len(lo):],b))
print(len(todo),'models,',bad,'to look at')
if '--apply' in sys.argv:
    assert not bad or '--accept' in sys.argv, 'nothing written'
    assert len(todo)==len(keys)==25
    for k,rows,extra,run in todo:
        r=json.load(open(F+k+'/results.json')); q=r['results']['JFICR_gen']; m=lambda s:(sum(s)/len(s),st.stdev(s)/len(s)**.5); h=[float(x['correct']) for x in J(O+k+'/samples_JFICR_gen.jsonl')]
        assert abs(q[acc]-m(h)[0])<1e-9 and abs(q[se]-m(h)[1])<1e-9,(k,q,m(h))
        q[acc],q[se]=m([float(x['correct']) for x in rows])
        r['JFICR_gen_id_176']={'note':'rerun on the corrected row; the other rows are of the original run','dataset':'TheFinAI/jp-icr','revision':json.load(open(N+'datasets.json'))['JFICR_gen']['revision'],'job':run['job']}
        with open(F+k+'/samples_JFICR_gen.jsonl','w') as w: w.writelines(json.dumps(x,ensure_ascii=False)+'\n' for x in rows)
        with open(F+k+'/responses.jsonl','a') as w: w.writelines(extra)
        json.dump(r,open(F+k+'/results.json','w'),indent=2,ensure_ascii=False); shutil.copy(N+k+'/run.json',F+k+'/run_icr176.json')
    print('written')
