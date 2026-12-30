"""audit_final.md = the text below + audit_parts/*.md + the scoring code, copied from the files."""
import os,ast,json,re,subprocess
D=os.environ['EBISU_ROOT']+'/'; F=D+'results/full-rec-1/'; P=lambda n:open(F+f'audit_parts/{n}.md').read().strip()
def grab(path,names):
    s=open(D+path).read(); t={n.name:n for n in ast.parse(s).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}; return '\n\n'.join(ast.get_source_segment(s,t[n]) for n in names)
sh=lambda c:subprocess.run(c,shell=True,capture_output=True,text=True).stdout.rstrip()
code=lambda s,l='python':f'```{l}\n{s}\n```\n'
fm=open(D+'FinBen/scripts/jp_vllm/audit/full_metrics.py').read(); base=fm[fm.index('r=random.Random(0)'):fm.index("dist={l:ig")].rstrip()
part=lambda s:open(D+'kai/audit_text.md').read().split(f'<!--{s}-->')[1].split('<!--')[0].strip()
o=['# EBISU full-rec-1：最终核对',part('intro'),'## A. 每次运行的设置',P('A').split('\n\n')[0],part('A1'),P('A').split('\n\n')[1],part('A2'),'## B. 数据',P('B'),part('B'),'## C. 打分',part('C'),
 '### JF-ICR / JF-KAI：抽取与 Macro-F1','JFICT_gen.yaml / JFKAI_gen.yaml：',code(sh(f"cd {D}FinBen/tasks/jp && sed -n '/^filter_list/,/^metadata/{{/^metadata/!p}}' JFICT_gen.yaml && echo --- && sed -n '/^filter_list/,/^metadata/{{/^metadata/!p}}' JFKAI_gen.yaml"),'yaml'),'finlm_eval `lm_eval/filters/extraction.py`：',code(grab('finlm_eval/lm_eval/filters/extraction.py',['RegexFilter'])),'`tasks/jp/jp_utils.py`（评测框架用）：',code(grab('FinBen/tasks/jp/jp_utils.py',['macro_f1','macro_f1_4labels','macro_f1_agg','macro_f1_4labels_agg'])),'`full_metrics.py`（独立复算）：',code(next(l for l in fm.splitlines() if l.startswith('def macro'))),'基线（`FinBen/scripts/jp_vllm/audit/full_metrics.py`）：',code(base),
 '### 思考与答案分离（`eval_jp.py`）',code(grab('FinBen/scripts/jp_vllm/eval_jp.py',['split_response'])),'### JF-TE 正式指标（`tasks/jp/jp_utils.py`；`NESTED_K = (1, 2, 3)`，`SAME_MAXIMAL_BONUS = 1e-6`）',code(grab('FinBen/tasks/jp/jp_utils.py',['_normalize_term_text','_extract_json_like_block','_parse_term_structure','_flatten_unique_terms','_collect_maximal_terms','term_max_prf','term_max_f1_agg','_term_groups','_match_groups','term_nested_doc','term_nested_agg'])),
 '### JF-TE 旧指标（只供对比）',code(grab('FinBen/tasks/jp/jp_utils.py',['term_hr_old_agg','term_max_f1_pooled_agg'])),
 '### FinBen 工作区',code('$ git log -1 --oneline\n'+sh(f'git -C {D}FinBen log -1 --oneline')+'\n$ git status --short --branch\n'+sh(f'git -C {D}FinBen status --short --branch')+'\n$ git diff --stat\n'+sh(f'git -C {D}FinBen diff --stat'),'text'),'## D. 结果',part('D'),P('D'),'## E. 完整性自检',P('E'),part('E'),'## F. 供独立复算的原始数据',part('F'),P('F')]
open(F+'audit_final.md','w').write('\n\n'.join(o)+'\n'); print(len('\n'.join(o)),'characters')
