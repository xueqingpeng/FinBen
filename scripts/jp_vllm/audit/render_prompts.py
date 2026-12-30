"""What each model really saw around the prompt: renders the stored requests as the server did and compares the token counts with the recorded ones (every 10th request)."""
import importlib.util,json,os,sys
B=os.environ['EBISU_ROOT']+'/'; F=B+'results/full-rec-1/'; W=os.environ['EBISU_SCRATCH']+'/weights/'; T=B+'FinBen/scripts/jp_vllm/templates/'
M={l.split('\t')[0]:l.rstrip('\n').split('\t') for l in open(B+'FinBen/scripts/jp_vllm/models.tsv') if l[0]!='#'}
for k in sys.argv[1:]:
    c=M[k]; repo,prompt=c[3],c[7]; w=W+repo.split('/')[1]; R=[json.loads(x) for i,x in enumerate(open(F+k+'/responses.jsonl')) if i%10==0]
    if 'gpt-oss' in repo.lower():
        import openai_harmony as h
        enc=h.load_harmony_encoding(h.HarmonyEncodingName.HARMONY_GPT_OSS)
        def ren(ms):
            s=h.SystemContent.new().with_conversation_start_date(os.environ['VLLM_SYSTEM_START_DATE'])
            t=enc.render_conversation_for_completion(h.Conversation.from_messages([h.Message.from_role_and_content(h.Role.SYSTEM,s)]+[h.Message.from_role_and_content(h.Role.USER,m['content']) for m in ms]),h.Role.ASSISTANT)
            return enc.decode(t),len(t)
        src='openai-harmony'
    else:
        from transformers import AutoTokenizer,PreTrainedTokenizerFast
        if 'DeepSeek' in repo:
            sp=importlib.util.spec_from_file_location('e',os.environ['SERVE_ENV']+'/lib/python3.12/site-packages/vllm/tokenizers/deepseek_v32_encoding.py'); e=importlib.util.module_from_spec(sp); sp.loader.exec_module(e)
            tok=PreTrainedTokenizerFast.from_pretrained(w); f=lambda ms:e.encode_messages(list(ms),thinking_mode='chat',drop_thinking=True); src='vLLM deepseek_v32_encoding'
        else:
            tok=AutoTokenizer.from_pretrained(w,trust_remote_code=c[10]=='qwen1'); kw={'enable_thinking':False} if prompt=='nothink' else {}
            if prompt not in ('-','nothink'): kw['chat_template']=open(T+prompt+'.jinja').read()
            f=lambda ms:tok.apply_chat_template(ms,tokenize=False,add_generation_prompt=True,**kw); src='templates/'+prompt+'.jinja' if 'chat_template' in kw else 'model repository'
        def ren(ms):
            s=f(ms); return s,len(tok.encode(s) if c[10]=='qwen1' else tok(s,add_special_tokens=False)['input_ids'])
    ok=0
    for r in R: s,n=ren(r['payload']['messages']); ok+=n==r['response']['usage']['prompt_tokens']
    q=r['payload']['messages'][0]['content'].strip(); i=s.find(q)
    json.dump({'key':k,'source':src,'checked':len(R),'token_counts_equal':ok,'before':s[:i],'after':s[i+len(q):],'kept_verbatim':i>=0},open(B+'FinBen/scripts/jp_vllm/audit/render/'+k+'.json','w'),ensure_ascii=False); print(k,src,f'{ok}/{len(R)}',repr(s[:i]),'|',repr(s[i+len(q):]),flush=True)
