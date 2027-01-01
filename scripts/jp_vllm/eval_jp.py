"""Run JFICR_gen, JFTE and JFKAI_gen through finlm_eval against a vLLM chat server.

Prompts, regex and metrics are those of tasks/jp. The harness scores only the final answer; reasoning, finish reason and
token counts are kept next to it. Runs in the finlm_eval environment (Python 3.11).
"""
import argparse
import hashlib
import json
import pathlib
import re
import time

HERE = pathlib.Path(__file__).resolve().parent
TASKS_DIR = HERE.parents[1] / "tasks" / "jp"
TASKS = {  # dataset_path in the YAMLs, and the revision that a new run takes (main on 2026-12-30)
    "JFICR_gen": ("TheFinAI/jp-icr", "0fb6348a0e6a56106e0bd1a8380e594a14be754e"),  # 302 rows, id 176 corrected
    "JFTE": ("TheFinAI/jp-te", "395a7e7f73fb3721ed53c14f565669d1ba653c93"),  # 254 rows
    "JFKAI_gen": ("TheFinAI/jp-kai", "0a5d2033f284187c5836d2fa4a7fb23bf3941382"),  # 285 rows, formerly JF-KRC-3
}
LABELS = {"JFICR_gen": r"[+\-][12]|0", "JFKAI_gen": "mitsubishi|mitsui|sumitomo|fuyo|sanwa|dkb|other"}  # classification tasks
THINK_OPEN, THINK_CLOSE = 151667, 151668  # <think>, </think> in every Qwen3 vocabulary


def resolve_datasets(out):
    from huggingface_hub import HfApi

    out = pathlib.Path(out)
    known = json.loads(out.read_text()) if out.exists() else {}  # a run keeps the revisions it started with
    info = {t: HfApi().dataset_info(p, revision=r) for t, (p, r) in TASKS.items() if t not in known}
    rows = known | {t: {"path": TASKS[t][0], "current_name": i.id, "revision": i.sha, "last_modified": str(i.last_modified)} for t, i in info.items()}
    out.write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))


def looped(text, tail=3000, longest=600, repeats=5):
    """True if the text ends in the same block (up to 600 characters) at least five times in a row, 60 characters or more in total."""
    t = text[-tail:].rstrip()
    for p in range(1, min(longest, len(t) // repeats) + 1):
        n = max(repeats * p, 60)
        if len(t) >= n and t[-n:-p] == t[-n + p:]:
            return True
    return False


def split_response(resp):
    """(reasoning, answer, facts) of one chat completion.

    vLLM's qwen3 parser takes everything before </think> as reasoning, also when the model never opened <think> (possible for
    the CPT model). Such a completion has no reasoning: its whole text is the answer.
    """
    c = resp["choices"][0]
    m, ids = c["message"], c.get("token_ids") or []
    reasoning, answer = m.get("reasoning") or m.get("reasoning_content") or "", m.get("content") or ""
    qwen = "gpt-oss" not in resp["model"].lower()
    untagged = bool(qwen and ids and THINK_OPEN not in ids and THINK_CLOSE not in ids)
    if untagged:
        reasoning, answer = "", reasoning + answer
    return reasoning, answer, {
        "finish_reason": c["finish_reason"], "stop_reason": c.get("stop_reason"),
        "truncated": c["finish_reason"] == "length", "has_reasoning": bool(reasoning.strip()), "untagged": untagged,
        "empty_answer": not answer.strip(), "loop": looped(answer or reasoning),
        "prompt_tokens": resp["usage"]["prompt_tokens"], "completion_tokens": resp["usage"]["completion_tokens"],
    }


def request_without_limit(payload):
    return json.dumps({k: v for k, v in payload.items() if k != "max_tokens"}, sort_keys=True)


def make_lm(args, log_path):
    from lm_eval.models.api_models import JsonChatStr
    from lm_eval.models.openai_completions import LocalChatCompletion

    done, stored = {}, {}
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            r = json.loads(line)
            done[r["key"]] = r["response"]
            stored.setdefault(request_without_limit(r["payload"]), []).append((r["payload"]["max_tokens"], r["response"]))
    log = None if args.stored_only else log_path.open("a")

    class VllmChat(LocalChatCompletion):
        def apply_chat_template(self, chat_history):
            # the parent cuts messages to max_length - max_gen_toks; the server refuses a prompt that does not fit instead
            return JsonChatStr(json.dumps(chat_history))

        async def fit(self, session, payload):
            """Direct models with a small context: fewer output tokens where prompt + limit would not fit."""
            url = self.base_url.split("/v1/")[0] + "/tokenize"
            async with session.post(url, json={"model": args.model, "messages": payload["messages"]}, headers=self.header) as r:
                r.raise_for_status()
                room = args.context - (await r.json())["count"]
            payload["max_tokens"] = min(payload["max_tokens"], max(room, 0))

        async def amodel_call(self, session, messages, *, generate=True, cache_keys=None, ctxlens=None, gen_kwargs=None, **kwargs):
            payload = self._create_payload(self.create_message(messages), generate=generate, gen_kwargs=dict(gen_kwargs), seed=self._seed)
            payload["return_token_ids"] = True
            if args.stored_only:  # same request, output limit as set or lowered by fit(); no server
                found = [x for x in stored.get(request_without_limit(payload), []) if x[0] <= payload["max_tokens"]]
                if not found and not args.context:
                    raise SystemExit("--stored-only: a request has no stored answer")
                payload["max_tokens"] = max(x[0] for x in found) if found else 0
                self.not_stored += not found
            elif args.context and not args.max_gen_toks:
                await self.fit(session, payload)
            key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
            if key not in done and payload["max_tokens"] < 1:  # the prompt alone fills the context: not sent, never cut
                done[key] = {"model": args.model, "usage": {"prompt_tokens": args.context, "completion_tokens": 0},
                             "choices": [{"message": {"content": ""}, "finish_reason": "prompt_too_long"}]}
            if key not in done:
                async with session.post(self.base_url, json=payload, headers=self.header) as r:
                    if not r.ok:
                        print("request failed:", r.status, (await r.text())[:500], flush=True)
                    r.raise_for_status()
                    resp = await r.json()
                resp.pop("prompt_token_ids", None)
                log.write(json.dumps({"key": key, "payload": payload, "response": resp}, ensure_ascii=False) + "\n")
                log.flush()
                done[key] = resp
            self.by_prompt[payload["messages"][-1]["content"]] = done[key]
            return [split_response(done[key])[1]]

    lm = VllmChat(base_url=args.base_url, model=args.model, num_concurrent=args.concurrency, timeout=7200, max_retries=5, seed=args.seed)
    lm.by_prompt, lm.not_stored = {}, 0
    return lm


def flags(task, sample, answer, parse_terms):
    if task in LABELS:
        pred = sample["filtered_resps"][0]
        # the regex takes the first match, so an answer with more than a bare label may be read wrongly
        if task == "JFKAI_gen" and pred != "[invalid]":
            pred = pred.lower()  # scored without regard to case
        return {"prediction": pred, "correct": bool(sample["exact_match"]), "invalid": pred == "[invalid]",
                "not_bare_label": not re.fullmatch(rf"\s*[\"'“]?({LABELS[task]})[\"'”]?\s*\.?\s*", answer, re.I)}
    pred = parse_terms(answer)
    return {"prediction": pred, "invalid": not pred and not re.search(r"\[\s*\]", answer)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--resolve-datasets", metavar="JSON", help="write the pinned dataset revisions (TASKS) and exit")
    p.add_argument("--base-url")
    p.add_argument("--model")
    p.add_argument("--out", type=pathlib.Path)
    p.add_argument("--datasets", type=pathlib.Path)
    p.add_argument("--max-gen-toks", type=int, default=16384, help="0: the limit of each task YAML")
    p.add_argument("--context", type=int, default=0, help="context length of the server")
    p.add_argument("--sampling", default="", help="e.g. temperature=0.6,top_p=0.95,top_k=20; empty: greedy, as in the YAMLs")
    p.add_argument("--seed", type=int, default=1234, help="sent with every request")
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--limit", type=int)
    p.add_argument("--stored-only", action="store_true", help="score the answers in responses.jsonl again, without a server; with --context, a request without an answer counts as too long for the context")
    p.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    args = p.parse_args()
    if args.resolve_datasets:
        return resolve_datasets(args.resolve_datasets)

    import sys

    sys.path.insert(0, str(TASKS_DIR))
    import transformers.processing_utils  # transformers 5 loads itself again on this import: it comes before the name is set

    if not hasattr(transformers, "AutoModelForVision2Seq"):  # gone in transformers 5; finlm_eval names it when it is imported
        transformers.AutoModelForVision2Seq = transformers.AutoModelForImageTextToText
    from jp_utils import _parse_term_structure
    from lm_eval import simple_evaluate
    from lm_eval.tasks import TaskManager
    from lm_eval.utils import handle_non_serializable

    t0 = time.time()
    revisions = json.loads(args.datasets.read_text())
    lm = make_lm(args, args.out / "responses.jsonl")
    res = simple_evaluate(
        model=lm, tasks=[{"task": t, "dataset_kwargs": {"revision": revisions[t]["revision"]}} for t in args.tasks],
        task_manager=TaskManager(include_path=str(TASKS_DIR), include_defaults=False), num_fewshot=0, limit=args.limit,
        gen_kwargs=",".join(filter(None, [f"max_gen_toks={args.max_gen_toks}" if args.max_gen_toks else "", args.sampling])) or None, apply_chat_template=True, log_samples=True)
    samples = res.pop("samples")
    old = args.out / "results.json"
    if old.exists():  # a run of some of the tasks keeps the finished results of the others
        old = json.loads(old.read_text())
        for part in ("results", "configs", "versions", "n-shot", "higher_is_better", "n-samples", "group_subtasks"):
            res[part] = {**old.get(part, {}), **res.get(part, {})}
    (args.out / "results.json").write_text(json.dumps({**res, "datasets": revisions, "limit": args.limit, "scored_from_stored_answers": args.stored_only}, indent=2, default=handle_non_serializable, ensure_ascii=False))
    for task, rows in samples.items():
        with (args.out / f"samples_{task}.jsonl").open("w") as f:
            for s in sorted(rows, key=lambda s: s["doc_id"]):
                reasoning, answer, facts = split_response(lm.by_prompt[s["doc"]["query"]])
                assert s["resps"] == [[answer]], (task, s["doc_id"])  # what was scored is the answer stored here
                f.write(json.dumps({"id": s["doc"]["id"], "gold": s["doc"]["answer"], **flags(task, s, answer, _parse_term_structure), **facts,
                                    "answer": answer, "reasoning": reasoning, "query": s["doc"]["query"]}, ensure_ascii=False) + "\n")
        print(task, len(rows), "rows", {k: v for k, v in res["results"][task].items() if k != "alias"}, flush=True)
    if args.stored_only:
        print("requests without a stored answer (too long for the context):", lm.not_stored)
    print(f"EVAL OK in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
