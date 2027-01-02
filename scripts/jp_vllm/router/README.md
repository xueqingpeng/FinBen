# gpt-5 and gpt-4o through an OpenAI-compatible router

The same rows, prompts, parsing and metrics as the open models in `..`. The models are requested as `gpt-5` and `gpt-4o` from GreatRouter (`https://endpoint.greatrouter.com`, `/v1/chat/completions`). The router offers no dated names and returns no date and no `system_fingerprint`, so the snapshot is not pinned.

| | gpt-5 | gpt-4o |
|---|---|---|
| reasoning effort | medium | – |
| output limit | 16,384 with the reasoning (`max_completion_tokens`) | that of each task YAML: JF-ICR 512, JF-TE 1,024, JF-KAI 512 |
| temperature | not sent, the router rejects it | 0 |
| stop `@@` | not sent, the router rejects it; `score.py` cuts the answer there | sent |
| seed | 1234 | 1234 |

Zero-shot, one user message with the `query` of the dataset, no system message, no constrained decoding, one run.

```bash
router/run.sh smoke                                          # model names, parameters, 5 rows per task
router/run.sh                                                # all rows; the same command resumes
source env.sh
$LMEVAL_ENV/bin/python router/score.py $EBISU_ROOT/results/openai-1/gpt-5     # and gpt-4o; no key
$LMEVAL_ENV/bin/python summarize.py $EBISU_ROOT/results/openai-1 --models router/models.tsv
$LMEVAL_ENV/bin/python router/tables.py $EBISU_ROOT/results/openai-1 $EBISU_ROOT/results/full-rec-1
```

The key comes from `GR_API_KEY` or is asked for on the terminal. It stays in memory: no file, log or stored request holds it. `fetch.py` stops when the answers have cost `--max-usd` (60) at list price.

| file | what it does |
|---|---|
| `smoke.py` | checks model names and parameters |
| `fetch.py` | sends the requests -> `<model>/responses.jsonl`, `run.json`, `failures.jsonl` |
| `score.py` | scores the stored answers through `eval_jp.py` -> `results.json`, `samples_*.jsonl` |
| `tables.py` | computes every score again with its own code, stops if `results.json` differs, writes `metrics_all.md` |
