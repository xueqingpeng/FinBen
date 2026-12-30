"""audit_final.md = the text below + audit_parts/*.md + the scoring code, copied from the files."""
import os,ast,json,re,subprocess
D=os.environ['EBISU_ROOT']+'/'; F=D+'results/full-rec-1/'; P=lambda n:open(F+f'audit_parts/{n}.md').read().strip()
def grab(path,names):
    s=open(D+path).read(); t={n.name:n for n in ast.parse(s).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}; return '\n\n'.join(ast.get_source_segment(s,t[n]) for n in names)
sh=lambda c:subprocess.run(c,shell=True,capture_output=True,text=True).stdout.rstrip()
code=lambda s,l='python':f'```{l}\n{s}\n```\n'
fm=open(D+'FinBen/scripts/jp_vllm/audit/full_metrics.py').read(); base=fm[fm.index('r=random.Random(0)'):fm.index("dist={l:ig")].rstrip()
part=lambda s:open(D+'FinBen/scripts/jp_vllm/audit/audit_text.md').read().split(f'<!--{s}-->')[1].split('<!--')[0].strip()
o=['# EBISU full-rec-1：最终核对',part('intro'),'## A. 每次运行的设置',P('A').split('\n\n')[0],part('A1'),P('A').split('\n\n')[1],part('A2'),'## B. 数据',P('B'),part('B'),'## C. 打分',part('C'),
 '### JF-ICR / JF-KAI：抽取与 Macro-F1','JFICT_gen.yaml / JFKAI_gen.yaml：',code(sh(f"cd {D}FinBen/tasks/jp && grep -h -A12 'filter_list' JFICT_gen.yaml && echo --- && grep -h -A13 'filter_list' JFKAI_gen.yaml"),'yaml'),'finlm_eval `lm_eval/filters/extraction.py`：',code(grab('finlm_eval/lm_eval/filters/extraction.py',['RegexFilter'])),'`FinBen/scripts/jp_vllm/audit/full_metrics.py`：',code(next(l for l in fm.splitlines() if l.startswith('def macro'))),'基线（`FinBen/scripts/jp_vllm/audit/full_metrics.py`）：',code(base),
 '### 思考与答案分离（`eval_jp.py`）',code(grab('FinBen/scripts/jp_vllm/eval_jp.py',['split_response'])),'### JF-TE 总表指标（`tasks/jp/jp_utils.py`）',code(grab('FinBen/tasks/jp/jp_utils.py',['_normalize_term_text','_extract_json_like_block','_parse_term_structure','_flatten_unique_terms','_collect_maximal_terms','term_hr_agg','term_max_prf','term_max_f1_agg','term_max_f1_pooled_agg'])),
 '### JF-TE 嵌套指标（试算；`FinBen/scripts/jp_vllm/audit/te_nested.py`、`FinBen/scripts/jp_vllm/audit/te_nested_1to1.py`）',code(grab('FinBen/scripts/jp_vllm/audit/te_nested.py',['groups'])+'\n\n'+grab('FinBen/scripts/jp_vllm/audit/te_nested_1to1.py',['nest','assign','nested_recall_1to1','nested_prf_1to1'])),
 '### FinBen 工作区',code('$ git rev-parse --short HEAD\n'+sh(f'git -C {D}FinBen rev-parse --short HEAD')+'\n$ git status --short\n'+sh(f'git -C {D}FinBen status --short')+'\n$ git diff --stat\n'+sh(f'git -C {D}FinBen diff --stat'),'text'),'## D. 结果',part('D'),P('D'),'## E. 完整性自检',P('E'),part('E'),'## F. 供独立复算的原始数据',part('F'),P('F')]
open(F+'audit_final.md','w').write('\n\n'.join(o)+'\n'); print(len('\n'.join(o)),'characters')
