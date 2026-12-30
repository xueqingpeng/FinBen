"""Two runs side by side (e.g. greedy and recommended sampling): compare.py RUN_A RUN_B, after submit.sh summary for both."""
import json
import pathlib
import sys

a, b = (pathlib.Path(p) for p in sys.argv[1:3])
A, B = ({(r["task"], r["key"]): r for r in json.loads((d / "summary.json").read_text())} for d in (a, b))
for task in ("JFICR_gen", "JFTE", "JFKAI_gen"):
    m = "max_f1" if task == "JFTE" else "accuracy"
    keys = [k for k in A if k[0] == task and k in B]
    print(f"\n### {task}: {a.name} -> {b.name}\n\n| model | n | {m} | truncated | loop | invalid | has_reasoning | tokens median |\n|" + "---|" * 8)
    for k in keys:
        x, y = A[k], B[k]
        assert x["n"] == y["n"], k
        c = lambda f: f"{round(x[f] * x['n'])} -> {round(y[f] * y['n'])}"
        print(f"| {x['model'].split('/')[1]} | {x['n']} | {x[m]:.3f} -> {y[m]:.3f} | {c('truncated')} | {c('loop')} | {c('invalid')} | {c('has_reasoning')} | {x['tokens_median']:.0f} -> {y['tokens_median']:.0f} |")
    t = lambda R: sum(round(R[k]["truncated"] * R[k]["n"]) for k in keys)
    print(f"\ntruncated in total: {t(A)} -> {t(B)} of {sum(A[k]['n'] for k in keys)}")
