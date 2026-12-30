"""results.json of a finished run: JF-TE F1 per document instead of pooled, from the stored answers (no model, no request)."""
import os,json,pathlib,sys
D=pathlib.Path(os.environ['EBISU_ROOT']); sys.path.insert(0,str(D/'FinBen/tasks/jp')); import jp_utils as J
for f in sorted((D/'results'/sys.argv[1]).glob('*/results.json')):
    if f.parent.name.startswith('te_f1_'): continue
    r=json.loads(f.read_text()); q=r['results']['JFTE']; s=[json.loads(x) for x in (f.parent/'samples_JFTE.jsonl').open()]; assert len(s)==254
    it=[(x['gold'],x['answer']) for x in s]; new=J.term_max_f1_agg(it); old=J.term_max_f1_pooled_agg(it)
    if abs(q['term_max_f1,none']-new)<1e-12: print(f.parent.name,'already'); continue
    assert abs(q['term_max_f1,none']-old)<1e-12,f  # the stored score is the old one, computed from these very answers
    assert all(abs(J.term_hr_old_agg(it)[k]-v)<1e-12 for k,v in q['term_hr,none'].items()),f
    q['term_max_f1,none']=new; q['term_max_f1_note']='per document (micro), rescored from the stored answers; the pooled score is in te_f1_pooled_old/'
    f.write_text(json.dumps(r,indent=2,ensure_ascii=False)); print(f.parent.name,f'{old:.4f} -> {new:.4f}')
