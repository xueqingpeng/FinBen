"""Sends every row of JF-ICR, JF-TE and JF-KAI to gpt-5 and gpt-4o behind an OpenAI-compatible router and stores the raw answers (score.py scores them).
Takes the key from GR_API_KEY or asks for the key on the terminal; it is kept in memory only. Resumes: an answered row is not sent again. Output: OUT/<model>/{responses,failures}.jsonl, run.json."""
import argparse,collections,concurrent.futures as cf,datetime,getpass,hashlib,json,os,pathlib,random,re,sys,threading,time,urllib.error,urllib.request
import yaml
HERE=pathlib.Path(__file__).resolve().parent; TD=HERE.parents[2]/'tasks/jp'; D=pathlib.Path(os.environ['EBISU_ROOT']); sys.path.insert(0,str(HERE.parent))
from eval_jp import TASKS
YAML={'JFICR_gen':'JFICT_gen','JFTE':'JFTE','JFKAI_gen':'JFKAI_gen'}; PRICE={'gpt-5':(1.25,10),'gpt-4o':(2.5,10)}   # USD per million tokens, list price of the router
GEN={t:yaml.load(re.sub(r'!function \S+','x',(TD/f'{f}.yaml').read_text()),Loader=yaml.SafeLoader)['generation_kwargs'] for t,f in YAML.items()}
def body(m,t,q):   # gpt-4o: as the direct open models; gpt-5: effort medium, 16,384 with the reasoning, no temperature and no stop (the router rejects both)
    b={'model':m,'messages':[{'role':'user','content':q}],'seed':1234}
    return {**b,'reasoning_effort':'medium','max_completion_tokens':16384} if m=='gpt-5' else {**b,'temperature':0.0,'max_tokens':GEN[t]['max_gen_toks'],'stop':GEN[t]['until'][:4]}
key_of=lambda b:hashlib.sha256(json.dumps(b,sort_keys=True).encode()).hexdigest()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--base-url',default='https://endpoint.greatrouter.com'); p.add_argument('--out',type=pathlib.Path,default=D/'results/openai-1'); p.add_argument('--models',nargs='+',default=['gpt-4o','gpt-5'],choices=list(PRICE))
    p.add_argument('--n',type=int); p.add_argument('--concurrency',type=int,default=16); p.add_argument('--max-usd',type=float,default=60,help='stop sending once the stored answers cost this much'); a=p.parse_args()
    B=a.base_url.rstrip('/'); B=B if B.endswith('/v1') else B+'/v1'
    from datasets import load_dataset
    rows={t:[x for v in load_dataset(r,'default',revision=s).values() for x in v][:a.n] for t,(r,s) in TASKS.items()}; print({t:len(v) for t,v in rows.items()},flush=True)
    KEY=os.environ.get('GR_API_KEY') or getpass.getpass('Router key (not shown, not stored): ').strip(); KEY or sys.exit('no key')
    lock=threading.Lock(); usd=collections.Counter(); stop=threading.Event()
    cost=lambda m,r:(r['usage']['prompt_tokens']*PRICE[m][0]+r['usage']['completion_tokens']*PRICE[m][1])/1e6
    def send(b):
        for i in range(7):
            if stop.is_set(): return None,'stopped'
            try:
                q=urllib.request.Request(B+'/chat/completions',data=json.dumps(b).encode(),headers={'Authorization':'Bearer '+KEY,'Content-Type':'application/json','User-Agent':'python-client'})
                with urllib.request.urlopen(q,timeout=900) as x: r=json.loads(x.read())
                if r.get('choices') and r.get('usage'): return r,None
                e='answer without choices or usage: '+json.dumps(r)[:300]
            except urllib.error.HTTPError as x:
                e=f'{x.code} '+x.read().decode(errors='replace').replace(KEY,'<key>')[:500]
                if x.code in (400,401,402,403,404,422): 
                    if x.code in (401,402,403): stop.set()
                    return None,e
            except Exception as x: e=repr(x).replace(KEY,'<key>')[:300]
            time.sleep(min(60,2**i*2)*(.5+random.random()))
        return None,e
    for m in a.models:
        o=a.out/m; o.mkdir(parents=True,exist_ok=True); f=o/'responses.jsonl'; done=set()
        if f.exists():
            for l in open(f): r=json.loads(l); done.add(r['key']); usd[m]+=cost(m,r['response'])
        J=[(t,x['id'],b) for t in TASKS for x in rows[t] for b in [body(m,t,x['query'])] if key_of(b) not in done]; print(f'{m}: {len(done)} stored, {len(J)} to send',flush=True); bad=[]; n=0; t0=datetime.datetime.now().astimezone()
        with open(f,'a') as log,cf.ThreadPoolExecutor(a.concurrency) as ex:
            fu={ex.submit(send,b):(t,i,b) for t,i,b in J}
            for z in cf.as_completed(fu):
                t,i,b=fu[z]; r,e=z.result(); n+=1
                if r: log.write(json.dumps({'key':key_of(b),'task':t,'id':i,'payload':b,'response':r},ensure_ascii=False)+'\n'); log.flush(); usd[m]+=cost(m,r)
                else: bad.append({'task':t,'id':i,'error':e})
                if sum(usd.values())>a.max_usd and not stop.is_set(): stop.set(); print('cost limit reached, stopping',flush=True)
                if n%50==0 or n==len(J): print(f'  {m} {n}/{len(J)}, failed {len(bad)}, about ${usd[m]:.2f}',flush=True)
        with open(o/'failures.jsonl','w') as g: g.writelines(json.dumps(x,ensure_ascii=False)+'\n' for x in bad)
        R=json.loads((o/'run.json').read_text()) if (o/'run.json').exists() else {'sessions':[]}
        R.update({'model_requested':m,'endpoint':B,'channel':'GreatRouter (Azure OpenAI according to its catalogue)','snapshot':'cannot be pinned: dated names are not available; the router returns only the name without a date and no system_fingerprint','models_returned':dict(collections.Counter(json.loads(l)['response'].get('model') for l in open(f))),
          'parameters':{t:{k:v for k,v in body(m,t,'').items() if k not in ('messages','model')} for t in TASKS},'not_sent':'temperature and stop (rejected by the router for gpt-5)' if m=='gpt-5' else None,'shots':0,'constrained_decoding':False,'datasets':{t:{'path':r,'revision':s,'rows':len(rows[t])} for t,(r,s) in TASKS.items()},'list_price_usd':round(usd[m],2)})
        R['sessions'].append({'start':t0.isoformat(timespec='seconds'),'end':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'sent':len(J),'failed':len(bad)}); (o/'run.json').write_text(json.dumps(R,indent=1,ensure_ascii=False))
        print(f'{m}: {len(J)-len(bad)} new answers, {len(bad)} failed',(bad[0]['error'][:300] if bad else ''),flush=True)
        if stop.is_set(): sys.exit('stopped early; run the same command again to continue')
    print('ALL DONE' if not any((a.out/m/'failures.jsonl').stat().st_size for m in a.models) else 'some rows failed: run the same command again to retry them')
if __name__=='__main__': main()
