"""Smoke test of gpt-5 and gpt-4o behind an OpenAI-compatible router: model names, which parameters get through, the first rows of each task.
Takes the key from GR_API_KEY or asks for it on the terminal; it is kept in memory only. Writes probes.jsonl, responses.jsonl and report.json (no headers)."""
import argparse,collections,concurrent.futures as cf,getpass,json,os,pathlib,re,sys,time,urllib.error,urllib.request
from datasets import load_dataset
from fetch import GEN,TASKS,body
p=argparse.ArgumentParser(); p.add_argument('--base-url',default='https://endpoint.greatrouter.com'); p.add_argument('--n',type=int,default=5); p.add_argument('--out',type=pathlib.Path,default=pathlib.Path(os.environ['EBISU_ROOT'])/'results/openai-smoke'); a=p.parse_args()
B=a.base_url.rstrip('/'); B=B if B.endswith('/v1') else B+'/v1'
KEY=os.environ.get('GR_API_KEY') or getpass.getpass('Router key (not shown, not stored): ').strip(); KEY or sys.exit('no key'); a.out.mkdir(parents=True,exist_ok=True)
def call(path,body=None):
    r=urllib.request.Request(B+path,data=json.dumps(body).encode() if body else None,headers={'Authorization':'Bearer '+KEY,'Content-Type':'application/json','User-Agent':'python-client'}); t=time.time()
    try:
        with urllib.request.urlopen(r,timeout=600) as x: return x.status,json.loads(x.read()),round(time.time()-t,1)
    except urllib.error.HTTPError as e: return e.code,e.read().decode(errors='replace').replace(KEY,'<key>')[:600],round(time.time()-t,1)
    except Exception as e: return 0,repr(e).replace(KEY,'<key>')[:600],round(time.time()-t,1)
def facts(s,r,dt):
    if s!=200: return {'status':s,'error':r,'seconds':dt}
    c,u=r['choices'][0],r.get('usage') or {}
    return {'status':s,'model':r.get('model'),'fingerprint':r.get('system_fingerprint'),'finish':c.get('finish_reason'),'prompt_tokens':u.get('prompt_tokens'),'completion_tokens':u.get('completion_tokens'),'reasoning_tokens':(u.get('completion_tokens_details') or {}).get('reasoning_tokens'),'answer':(c['message'].get('content') or '')[:80],'seconds':dt}
s,r,_=call('/models'); ids=[x['id'] for x in r.get('data',[])] if s==200 else []; print('models on the router:',[i for i in ids if re.search(r'gpt-?(5|4o)(?![.\d])',i)] or (s,str(r)[:200]),flush=True)
rows={t:[x for v in load_dataset(r,'default',revision=s).values() for x in v][:a.n] for t,(r,s) in TASKS.items()}; q=rows['JFICR_gen'][0]['query']; m5=[{'role':'user','content':'Is 7919 a prime number? Answer yes or no.'}]; m4=[{'role':'user','content':'Write the numbers from 1 to 60, separated by spaces.'}]
P=[('gpt-5','snapshot name',{'model':'gpt-5-2025-08-07','messages':m5,'max_completion_tokens':2000}),('gpt-4o','snapshot name',{'model':'gpt-4o-2024-11-20','messages':m4,'max_tokens':20}),
 ('gpt-5','effort minimal (should give 0 reasoning tokens)',{'model':'gpt-5','messages':m5,'max_completion_tokens':2000,'reasoning_effort':'minimal'}),('gpt-5','effort high',{'model':'gpt-5','messages':m5,'max_completion_tokens':4000,'reasoning_effort':'high'}),
 ('gpt-5','effort invalid value (should fail)',{'model':'gpt-5','messages':m5,'max_completion_tokens':500,'reasoning_effort':'nonsense'}),
 ('gpt-5','limit 32 (should stop at length)',{'model':'gpt-5','messages':m5,'max_completion_tokens':32}),('gpt-5','temperature 0',{'model':'gpt-5','messages':m5,'max_completion_tokens':2000,'temperature':0}),('gpt-5','stop',{'model':'gpt-5','messages':m5,'max_completion_tokens':2000,'stop':['@@']}),
 ('gpt-4o','limit 20 (should stop at length)',{'model':'gpt-4o','messages':m4,'max_tokens':20}),('gpt-4o','stop " 7" (should end after 6)',{'model':'gpt-4o','messages':m4,'max_tokens':200,'stop':[' 7']}),
 ('gpt-4o','seed + temperature 0, 1st',{'model':'gpt-4o','messages':m4,'max_tokens':200,'temperature':0,'seed':1234}),('gpt-4o','seed + temperature 0, 2nd',{'model':'gpt-4o','messages':m4,'max_tokens':200,'temperature':0,'seed':1234}),('gpt-4o','temperature 5 (should fail)',{'model':'gpt-4o','messages':m4,'max_tokens':20,'temperature':5})]
J=[(m,t,x,body(m,t,x['query'])) for m in ('gpt-5','gpt-4o') for t in GEN for x in rows[t]]
with cf.ThreadPoolExecutor(6) as ex: rp=list(ex.map(lambda z:call('/chat/completions',z[2]),P)); rj=list(ex.map(lambda z:call('/chat/completions',z[3]),J))
with open(a.out/'probes.jsonl','w') as f:
    for (m,n,b),z in zip(P,rp): f.write(json.dumps({'probe':n,'payload':b,'status':z[0],'response':z[1],'seconds':z[2]},ensure_ascii=False)+'\n'); print(f'[{m}] {n}:',json.dumps(facts(*z),ensure_ascii=False)[:420])
with open(a.out/'responses.jsonl','w') as f:
    for (m,t,x,b),z in zip(J,rj): f.write(json.dumps({'task':t,'id':x['id'],'gold':x['answer'],'payload':b,'status':z[0],'response':z[1],'seconds':z[2]},ensure_ascii=False)+'\n')
rep={'base_url':B,'models_listed':ids,'rows':{}}
for m in ('gpt-5','gpt-4o'):
    for t in GEN:
        k=[facts(*z) for (mm,tt,_,_),z in zip(J,rj) if (mm,tt)==(m,t)]; g=[y for y in k if y['status']==200]; S=lambda n:sum(y[n] or 0 for y in g)
        rep['rows'][f'{m} {t}']=e={'ok':len(g),'failed':len(k)-len(g),'returned_model':dict(collections.Counter(str(y['model']) for y in g)),'finish':dict(collections.Counter(str(y['finish']) for y in g)),'prompt_tokens':S('prompt_tokens'),'completion_tokens':S('completion_tokens'),'reasoning_tokens':S('reasoning_tokens'),'empty':sum(not y['answer'].strip() for y in g),'max_seconds':max(y['seconds'] for y in k),'first_error':next((y['error'] for y in k if y['status']!=200),None)}; print(m,t,json.dumps(e,ensure_ascii=False)[:700])
(a.out/'report.json').write_text(json.dumps(rep,indent=1,ensure_ascii=False)); print('written to',a.out)
