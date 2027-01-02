from sklearn.metrics import f1_score

def macro_f1_score(items):
    unzipped_list = list(zip(*items))
    golds = unzipped_list[0]
    preds = unzipped_list[1]
    fscore = f1_score(golds, preds, average="macro")
    return fscore



import re
import json
import ast
from typing import List, Dict, Any, Tuple, Union

import numpy as np
from scipy.optimize import linear_sum_assignment


# ==========================
# Macro-F1 of the classification tasks (JF-ICR, JF-KAI)
# ==========================

def macro_f1(references, predictions):
    """One row as (gold, prediction); the score is computed in macro_f1_agg."""
    return references[0], predictions[0]


def macro_f1_4labels(references, predictions):
    """One row as (gold, prediction); the score is computed in macro_f1_4labels_agg."""
    return references[0], predictions[0]


def macro_f1_agg(items: List[Tuple[str, str]], leave_out: Tuple[str, ...] = ()) -> float:
    """
    Mean of the F1 of the labels that occur in the gold answers, without regard
    to case. A prediction that is none of these labels (also "[invalid]", no
    label found) is a miss of its gold label and no class of its own.
    """
    golds = [gold.lower() for gold, _ in items]
    preds = [pred.lower() for _, pred in items]
    scores = []
    for label in sorted(set(golds) - set(leave_out)):
        tp = sum(g == p == label for g, p in zip(golds, preds))
        scores.append(2 * tp / (golds.count(label) + preds.count(label)))
    return sum(scores) / len(scores) if scores else 0.0


def macro_f1_4labels_agg(items: List[Tuple[str, str]]) -> float:
    """JF-ICR: Macro-F1 without the F1 of the label -2 (one gold row). All rows count for the other labels."""
    return macro_f1_agg(items, leave_out=("-2",))


# ==========================
# Utility functions
# ==========================

def _normalize_term_text(t: str) -> str:
    """
    Normalize a financial term:
      - trim leading/trailing whitespace
      - remove all whitespace characters (spaces, newlines, etc.)
    This tends to work well for Japanese financial terms.
    """
    if not isinstance(t, str):
        t = str(t)
    t = t.strip()
    t = re.sub(r"\s+", "", t)
    return t


def _extract_json_like_block(raw: str) -> Union[str, None]:
    """
    Extract the first JSON-like array block from model output.
    Matches:
      - starting with '[' and ending with ']'
      - across multiple lines
    """
    if not isinstance(raw, str):
        raw = str(raw)
    m = re.search(r"\[[\s\S]*\]", raw)
    if not m:
        return None
    return m.group(0)


def _parse_term_structure(raw: Any) -> List[List[str]]:
    """
    Normalize gold/pred outputs into List[List[str]] format.

    Supports:
      - Python objects (list / list-of-lists)
      - JSON strings
      - Python literal strings (single quotes, etc.)
      - text containing extra content with an embedded "[ ... ]" block
    """
    # Already a list
    if isinstance(raw, list):
        obj = raw
    else:
        s = str(raw).strip()

        # Try JSON first
        try:
            obj = json.loads(s)
        except Exception:
            # Extract JSON-like substring
            block = _extract_json_like_block(s)
            if block is None:
                return []
            # Try JSON again
            try:
                obj = json.loads(block)
            except Exception:
                # Single quotes → double quotes
                block2 = block.replace("'", '"')
                try:
                    obj = json.loads(block2)
                except Exception:
                    # Last fallback: literal eval
                    try:
                        obj = ast.literal_eval(block)
                    except Exception:
                        return []

    # Normalize to List[List[str]]
    if isinstance(obj, list):
        if all(isinstance(x, str) for x in obj):
            # ["t1","t2"] -> [["t1","t2"]]
            obj = [obj]
        elif all(isinstance(x, list) for x in obj):
            pass
        else:
            # Mixed structures: only keep list[str] elements
            cleaned = []
            for x in obj:
                if isinstance(x, list) and all(isinstance(y, str) for y in x):
                    cleaned.append(x)
            obj = cleaned
    else:
        return []

    norm_struct: List[List[str]] = []
    for sub in obj:
        if not isinstance(sub, list):
            continue
        terms = []
        for t in sub:
            if not isinstance(t, str):
                t = str(t)
            terms.append(t)
        if terms:
            norm_struct.append(terms)

    return norm_struct


def _flatten_unique_terms(structs: List[List[List[str]]]) -> List[str]:
    """
    structs: [terms_for_sample_1, terms_for_sample_2, ...]
             each sample is List[List[str]]

    Flatten into a single list and deduplicate
    while preserving first-seen order.
    """
    seen = set()
    flat = []
    for struct in structs:
        for group in struct:
            for t in group:
                nt = _normalize_term_text(t)
                if not nt:
                    continue
                if nt not in seen:
                    seen.add(nt)
                    flat.append(nt)
    return flat


def _collect_maximal_terms(
    structs: List[List[List[str]]],
    is_gold: bool = True
) -> List[str]:
    """
    Collect maximal financial terms across all samples.

    For gold:
      - the first element of each group is the maximal term

    For predictions:
      - choose the longest normalized string within the group

    Returns a deduplicated flat list (order preserved).
    """
    seen = set()
    result = []

    for struct in structs:
        for group in struct:
            if not group:
                continue

            if is_gold:
                candidate = group[0]
            else:
                candidate = max(group, key=lambda x: len(_normalize_term_text(x)))

            nt = _normalize_term_text(candidate)
            if not nt:
                continue
            if nt not in seen:
                seen.add(nt)
                result.append(nt)

    return result


# ==========================
# Nested terms (one-to-one group matching) & Maximal F1
# ==========================

NESTED_K = (1, 2, 3)
SAME_MAXIMAL_BONUS = 1e-6  # breaks ties between assignments of equal total Jaccard


def _term_groups(raw: Any) -> List[List[str]]:
    """Groups of one document: terms normalized and deduplicated, order kept, empty groups dropped."""
    groups = []
    for group in _parse_term_structure(raw):
        terms = list(dict.fromkeys(n for n in map(_normalize_term_text, group) if n))
        if terms:
            groups.append(terms)
    return groups


def _match_groups(gold: List[List[str]], pred: List[List[str]]):
    """
    One-to-one matching of the gold and predicted groups of one document.

      1. largest total Jaccard (over the terms of the groups);
      2. of these, the most pairs with the same maximal term;
      3. of these, the solution that the solver returns for groups sorted by
         (maximal term, all terms), so the order of the output has no effect.

    Pairs with Jaccard 0 are dropped. The maximal term is the first term of a
    gold group and the longest term of a predicted group.
    Returns the sorted gold groups, the sorted predicted groups and
    {gold index: predicted index}.
    """
    gold = sorted(gold, key=lambda g: (g[0], tuple(g)))
    pred = sorted(pred, key=lambda p: (max(p, key=len), tuple(p)))
    if not gold or not pred:
        return gold, pred, {}
    jaccard = np.array([[len(set(g) & set(p)) / len(set(g) | set(p)) for p in pred] for g in gold])
    same = np.array([[g[0] == max(p, key=len) for p in pred] for g in gold])
    rows, cols = linear_sum_assignment(-(jaccard + SAME_MAXIMAL_BONUS * same))
    return gold, pred, {int(i): int(j) for i, j in zip(rows, cols) if jaccard[i, j] > 0}


def term_nested_doc(gold_raw: Any, pred_raw: Any) -> Dict[str, Any]:
    """
    Nested-term scores of one document. Nested terms: all terms of a gold
    group after the first; all terms of a predicted group but the longest.

    nested_r_at_K / nested_r_all: mean over the gold groups with nested terms of
    the share found among the first K / all nested terms of the matched group
    (0 without a match); None if no gold group has nested terms.
    nested_tp / _fp / _fn: within matched groups; the nested terms of
    predicted groups without a match are FP.
    """
    gold, pred, match = _match_groups(_term_groups(gold_raw), _term_groups(pred_raw))
    nested_pred = [[t for t in p if t != max(p, key=len)] for p in pred]
    recalls = {k: [] for k in (*NESTED_K, None)}
    tp = fp = fn = 0
    for i, g in enumerate(gold):
        want, got = set(g[1:]), nested_pred[match[i]] if i in match else []
        tp += len(want & set(got))
        fp += len(set(got) - want)
        fn += len(want - set(got))
        if want:
            for k in recalls:
                recalls[k].append(len(want & set(got[:k])) / len(want))
    fp += sum(len(n) for j, n in enumerate(nested_pred) if j not in match.values())
    out = {f"nested_r_at_{k}" if k else "nested_r_all": sum(v) / len(v) if v else None for k, v in recalls.items()}
    return {**out, "nested_tp": tp, "nested_fp": fp, "nested_fn": fn}


def term_nested_agg(items: List[Tuple[Any, Any]]) -> Dict[str, float]:
    """
    Nested-term scores. Recalls: mean over the documents that have gold nested
    terms. Precision, recall, F1: TP, FP and FN summed over all documents.
    """
    docs = [term_nested_doc(gold_raw, pred_raw) for gold_raw, pred_raw in items]
    out = {}
    for name in [f"nested_r_at_{k}" for k in NESTED_K] + ["nested_r_all"]:
        values = [d[name] for d in docs if d[name] is not None]
        out[name] = sum(values) / len(values) if values else 0.0
    tp, fp, fn = (sum(d[f"nested_{x}"] for d in docs) for x in ("tp", "fp", "fn"))
    out.update(nested_tp=tp, nested_fp=fp, nested_fn=fn,
               nested_precision=tp / (tp + fp) if tp + fp else 0.0,
               nested_recall=tp / (tp + fn) if tp + fn else 0.0,
               nested_f1=2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return out


K_VALUES = (1, 5, 10)


def term_hr_old_agg(items: List[Tuple[Any, Any]]) -> Dict[str, float]:
    """
    HR@K, for comparison only; the scored nested-term metric is term_nested_agg.
    Per-sample HR@K over all terms, then averaged across samples.
    K is defined in K_VALUES.
    items: list of (gold, pred)
    """
    zeros = {f"hr_at_{k}": 0.0 for k in K_VALUES}
    if not items:
        return zeros

    # accumulate per-sample HR
    sum_hr = {f"hr_at_{k}": 0.0 for k in K_VALUES}
    valid_samples = 0

    for gold_raw, pred_raw in items:
        gold_struct = _parse_term_structure(gold_raw)
        pred_struct = _parse_term_structure(pred_raw)

        # flatten per-sample terms
        gold_terms_flat = _flatten_unique_terms([gold_struct])
        pred_terms_flat = _flatten_unique_terms([pred_struct])

        gold_term_set = set(gold_terms_flat)
        if not gold_term_set:
            # skip samples with no gold terms
            continue

        valid_samples += 1

        if not pred_terms_flat:
            # this sample contributes 0 to all hr_k
            continue

        for K in K_VALUES:
            k_eff = min(K, len(pred_terms_flat))
            pred_top_k = pred_terms_flat[:k_eff]
            pred_top_k_set = set(pred_top_k)

            hit_count = len(gold_term_set & pred_top_k_set)
            hr = hit_count / len(gold_term_set)

            sum_hr[f"hr_at_{K}"] += hr

    if valid_samples == 0:
        return zeros

    # average over valid samples and round to 4 decimals
    avg_hr = {
        f"hr_at_{K}": round(sum_hr[f"hr_at_{K}"] / valid_samples, 4)
        for K in K_VALUES
    }
    return avg_hr


def term_max_prf(items: List[Tuple[Any, Any]]) -> Dict[str, float]:
    """
    Maximal financial term precision / recall / F1, micro over documents.

    Within each document the gold and the predicted maximal terms are
    deduplicated and compared; TP, FP and FN are summed over all documents.
    Documents with an empty gold answer count (every prediction there is an
    FP); an answer that cannot be parsed is an empty prediction.
    """
    tp = fp = fn = 0
    for gold_raw, pred_raw in items:
        gold_max = set(_collect_maximal_terms([_parse_term_structure(gold_raw)], is_gold=True))
        pred_max = set(_collect_maximal_terms([_parse_term_structure(pred_raw)], is_gold=False))
        tp += len(gold_max & pred_max)
        fp += len(pred_max - gold_max)
        fn += len(gold_max - pred_max)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def term_max_f1_agg(items: List[Tuple[Any, Any]]) -> float:
    """
    Aggregation function for maximal financial term F1 (micro over documents).
    """
    return float(term_max_prf(items)["f1"])


def term_max_f1_pooled_agg(items: List[Tuple[Any, Any]]) -> float:
    """
    Pooled maximal financial term F1, for comparison only: the terms of
    all documents are pooled and deduplicated before they are compared.
    """
    if not items:
        return 0.0

    gold_raw_list = [g for g, _ in items]
    pred_raw_list = [p for _, p in items]

    gold_structs = [_parse_term_structure(g) for g in gold_raw_list]
    pred_structs = [_parse_term_structure(p) for p in pred_raw_list]

    gold_max_terms = _collect_maximal_terms(gold_structs, is_gold=True)
    pred_max_terms = _collect_maximal_terms(pred_structs, is_gold=False)

    gold_max_set = set(gold_max_terms)
    pred_max_set = set(pred_max_terms)

    if not gold_max_set and not pred_max_set:
        return 0.0

    tp = len(gold_max_set & pred_max_set)
    precision = tp / len(pred_max_set) if pred_max_set else 0.0
    recall = tp / len(gold_max_set) if gold_max_set else 0.0

    if precision + recall == 0.0:
        return 0.0

    f1 = 2 * precision * recall / (precision + recall)
    return float(f1)


# ==========================
# process_results
# ==========================

def process_results(doc: Dict[str, Any], results: List[str]) -> Dict[str, Any]:
    """
    Per-sample handler for the Japanese financial term extraction task.

    doc:
      - doc["query"]   : model input text
      - doc["answer"]  : ground-truth term structure (JSON string or list-of-lists)

    results:
      - list of model outputs (we take results[0])
    """
    gold_answer = doc["answer"]
    pred_answer = results[0]

    # Both metrics share the same (gold, pred) pair
    pair = (gold_answer, pred_answer)

    return {
        "term_nested": pair,
        "term_max_f1": pair,
    }
