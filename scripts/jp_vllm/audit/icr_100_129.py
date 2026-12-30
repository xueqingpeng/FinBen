"""JF-ICR without id 100 against without id 129 (official since 2026-12-30), from the stored answers. Tables unchanged; writes icr_100_129.md only."""
import os,json,collections
D=os.environ['EBISU_ROOT']+'/'; F=D+'results/full-rec-1/'; L=['+2','+1','0','-1','-2']
def f1s(g,p): return [2*sum(a==b==l for a,b in zip(g,p))/(g.count(l)+p.count(l)) for l in L]
off={r['key']:r['accuracy'] for r in json.load(open(F+'summary.json')) if r['task']=='JFICR_gen'}
R={}; 
for l in open(D+'FinBen/scripts/jp_vllm/models.tsv'):
    if l.startswith('#'): continue
    m=l.split('\t')[0]; s=[json.loads(x) for x in open(F+'before_302/'+m+'/samples_JFICR_gen.jsonl')]; assert len(s)==303; v=[]
    for drop in(100,129):
        t=[x for x in s if x['id']!=drop]; g=[x['gold'] for x in t]; p=[x['prediction'] for x in t]; c=f1s(g,p); v+=[sum(a==b for a,b in zip(g,p))/302,sum(c)/5,c[4],p.count('-2'),sum(c[:4])/4]
    assert abs(v[5]-off[m])<1e-12
    R[m]=v+[next(x['prediction'] for x in s if x['id']==i) for i in(87,100,129)]
rk=lambda i:{m:1+sum(q[i]>v[i]+1e-12 for q in R.values()) for m,v in R.items()}
r=[rk(i) for i in(0,5,1,6,9)]
o=['# JF-ICR: without id 100 (interim) or without id 129 (tables now)','','302 rows each. F1(-2)/5 is what the class -2 adds to Macro-F1. Ranks in brackets.','','| key | Acc, no 100 | Acc, no 129 | Macro-F1, no 100 | Macro-F1, no 129 | F1(-2), no 100 | F1(-2), no 129 | F1(-2)/5, no 129 | predictions -2, no 129 | Macro-F1 of the other 4 labels, no 129 | id 87 | id 100 | id 129 |','|'+'---|'*13]
for m,v in sorted(R.items(),key=lambda x:-x[1][6]): o.append(f"| {m} | {v[0]:.4f} ({r[0][m]}) | {v[5]:.4f} ({r[1][m]}) | {v[1]:.4f} ({r[2][m]}) | {v[6]:.4f} ({r[3][m]}) | {v[2]:.4f} | {v[7]:.4f} | {v[7]/5:.4f} | {v[8]} | {v[9]:.4f} ({r[4][m]}) | {v[10]} | {v[11]} | {v[12]} |")
for d in(100,129):
    g=[x['gold'] for x in s if x['id']!=d]; c=collections.Counter(g); o+=['',f"Without {d}: labels {dict((l,c[l]) for l in L)}; always +1: Acc {c['+1']/302:.4f}, Macro-F1 {sum(f1s(g,['+1']*302))/5:.4f}"]
o+=['',f"id 87 answered -2 by {sum(v[10]=='-2' for v in R.values())} of 25: {', '.join(m for m,v in R.items() if v[10]=='-2')}"]
print('rank changes Acc',[(m,r[0][m],r[1][m]) for m in R if r[0][m]!=r[1][m]],'\nMacro',[(m,r[2][m],r[3][m]) for m in R if r[2][m]!=r[3][m]],'\nMacro5 -> Macro4 (no 129)',[(m,r[3][m],r[4][m]) for m in R if abs(r[3][m]-r[4][m])>1])
open(F+'icr_100_129.md','w').write('\n'.join(o)+'\n'); print('\n'.join(o))
open(F+'icr_100_129.md','a').write('''
## How the data labels negations (read by hand, 303 rows)

- Negative labels (2 x -2, 14 x -1): not disclosed or no comment: 86, 87, 91, 95, 107, 117; undecided or no target: 97, 109, 110, 118; the action asked about is turned down: 287, 301, 302; other: 90, 108, and 129.
- "We will not do X": 33 is 0, 79 is +1, 287 is -1 (asked about that very action), 100 is +2, 129 is -2. "We will not change X" (2: +1, 122: +2) keeps a policy and is another case.
- Declining to answer is not always negative: 14, 66, 141, 143, 255 are 0; 94, 147 are +1; 282 is +2. id 87, the other -2, only declines to answer.
''')
