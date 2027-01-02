"""Scores the stored answers of fetch.py with the harness through eval_jp.py: same prompts, regex, metrics and output files as the open models. No request to the router, no key.
    score.py RUN_DIR/<model> [--limit N]"""
import json,os,pathlib,sys
HERE=pathlib.Path(__file__).resolve().parent; sys.path[:0]=[str(HERE.parent),str(HERE)]
import eval_jp,fetch
o=pathlib.Path(sys.argv[1]).resolve(); m=o.name; ds=o.parent/'datasets.json'; LM=[]
def make_lm(args,log):
    from lm_eval.models.api_models import JsonChatStr
    from lm_eval.models.openai_completions import LocalChatCompletion
    S={}
    for l in open(log):
        r=json.loads(l); assert r['key'] not in S and r['key']==fetch.key_of(r['payload']); S[r['key']]=r['response']
    class Stored(LocalChatCompletion):
        def apply_chat_template(self,h): return JsonChatStr(json.dumps(h))
        async def amodel_call(self,session,messages,*,generate=True,cache_keys=None,ctxlens=None,gen_kwargs=None,**kw):
            p=self._create_payload(self.create_message(messages),generate=generate,gen_kwargs=dict(gen_kwargs),seed=self._seed); q=p['messages'][-1]['content']; assert len(p['messages'])==1 and p['messages'][0]['role']=='user'
            b={'model':m,'messages':[{'role':'user','content':q}],'seed':p['seed']}; b.update({'reasoning_effort':'medium','max_completion_tokens':p['max_tokens']} if m=='gpt-5' else {k:p[k] for k in ('temperature','max_tokens','stop')})   # the request the harness would send
            r=json.loads(json.dumps(S[fetch.key_of(b)])); c=r['choices'][0]['message']; t=c.get('content') or ''; has=any(x in t for x in ('@@','＠＠')); self.seen+=has
            if m=='gpt-5': c['content']=min((t.split(x)[0] for x in p['stop'] if x),key=len,default=t)   # the router takes no stop for gpt-5: cut at the first stop string, as the harness does
            self.by_prompt[q]=r; return [eval_jp.split_response(self.by_prompt[q])[1]]
    lm=Stored(base_url='http://127.0.0.1:9/v1/chat/completions',model=m,num_concurrent=8,max_retries=1,seed=args.seed); lm.by_prompt,lm.not_stored,lm.seen={},0,0; LM.append(lm); return lm
eval_jp.make_lm=make_lm; ds.exists() or eval_jp.resolve_datasets(ds)
sys.argv=['eval_jp.py','--stored-only','--model',m,'--out',str(o),'--datasets',str(ds),'--max-gen-toks','16384' if m=='gpt-5' else '0',*sys.argv[2:]]; eval_jp.main()
import collections
print('answers with @@ or ＠＠:',LM[0].seen); G=collections.defaultdict(list)
for l in open(o/'responses.jsonl'): r=json.loads(l); G[r['task']].append(r['response'])
for t,v in G.items(): print(t,len(v),'finish',dict(collections.Counter(x['choices'][0]['finish_reason'] for x in v)),'empty',sum(not (x['choices'][0]['message'].get('content') or '').strip() for x in v),'output tokens',sum(x['usage']['completion_tokens'] for x in v),'longest',max(x['usage']['completion_tokens'] for x in v),'models',dict(collections.Counter(x.get('model') for x in v)))
