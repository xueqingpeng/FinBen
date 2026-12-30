"""Metrics and output statistics of one run: summary.md and summary.json in the run directory."""
import argparse
import json
import pathlib
import statistics as st
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tasks" / "jp"))
from jp_utils import term_hr_old_agg, term_max_f1_pooled_agg, term_max_prf, term_nested_agg

p = argparse.ArgumentParser()
p.add_argument("run", type=pathlib.Path)
p.add_argument("--models", type=pathlib.Path, required=True)
a = p.parse_args()

EXCLUDE = json.loads((pathlib.Path(__file__).resolve().parent / "exclude.json").read_text())  # rows that are run but not scored, by id
rows = []
for line in a.models.read_text().splitlines():
    if line.startswith("#"):
        continue
    key, chain, stage, repo, *_ = line.split("\t")
    d = a.run / key
    if not (d / "results.json").exists():
        print("not finished:", key)
        continue
    res = json.loads((d / "results.json").read_text())["results"]
    for task in ("JFICR_gen", "JFTE", "JFKAI_gen"):
        if task not in res:
            continue
        s = [json.loads(x) for x in (d / f"samples_{task}.jsonl").open()]
        if task != "JFTE":
            assert abs(sum(x["correct"] for x in s) / len(s) - res[task]["exact_match,score-first"]) < 1e-9, (key, task)
        s = [x for x in s if str(x["id"]) not in EXCLUDE.get(task, {})]
        r = {"key": key, "chain": chain, "stage": stage, "model": repo, "task": task, "n": len(s)}
        if task != "JFTE":
            r["accuracy"] = sum(x["correct"] for x in s) / len(s)
            r["not_bare_label"] = sum(x["not_bare_label"] for x in s) / len(s)
        else:
            pairs = [(x["gold"], x["answer"]) for x in s]
            m = term_max_prf(pairs)
            r.update(max_f1=m["f1"], max_p=m["precision"], max_r=m["recall"], max_f1_pooled_old=term_max_f1_pooled_agg(pairs))
            if abs(m["f1"] - res[task]["term_max_f1,none"]) > 1e-9:
                print(f"{key}: results.json has another JF-TE F1 ({res[task]['term_max_f1,none']:.4f}), scored before the change to F1 per document")
            nested = term_nested_agg(pairs)
            if res[task].get("term_nested,none") != nested:
                print(f"{key}: results.json has other or no nested-term scores, scored before the change of 2026-12-30")
            r.update(nested)
            r.update(term_hr_old_agg(pairs))  # HR@K, for comparison only
        for k in ("invalid", "truncated", "has_reasoning", "untagged", "empty_answer", "loop"):
            r[k] = sum(x[k] for x in s) / len(s)
        r["stopped_at_@@"] = sum(x["stop_reason"] == "@@" for x in s)
        t = [x["completion_tokens"] for x in s]
        r.update(tokens_median=st.median(t), tokens_max=max(t))
        rows.append(r)

(a.run / "summary.json").write_text(json.dumps(rows, indent=2))
pct = lambda v: f"{100 * v:.1f}%"
out = []
for task, metrics in (("JFICR_gen", ["accuracy"]), ("JFTE", ["max_f1", "max_p", "max_r", "nested_r_at_1", "nested_r_at_2", "nested_r_at_3", "nested_r_all", "nested_precision", "nested_recall", "nested_f1", "max_f1_pooled_old", "hr_at_1", "hr_at_5", "hr_at_10"]), ("JFKAI_gen", ["accuracy"])):
    if not any(r["task"] == task for r in rows):
        continue
    rates = ["invalid", "truncated", "has_reasoning", "untagged", "loop"] + (["not_bare_label"] if task != "JFTE" else [])
    head = ["model", "n", *[m + " (old)" if m.startswith("hr_at") else m for m in metrics], *rates, "tokens median / max"]
    out += [f"### {task}", ""] + [f"Without id {i}: {why}\n" for i, why in EXCLUDE.get(task, {}).items()]
    out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join([r["model"].split("/")[1], str(r["n"]), *[f"{r[m]:.4f}" for m in metrics], *[pct(r[k]) for k in rates],
                               f"{r['tokens_median']:.0f} / {r['tokens_max']}"]) + " |" for r in rows if r["task"] == task]
    out.append("")
(a.run / "summary.md").write_text("\n".join(out))
print("\n".join(out))
