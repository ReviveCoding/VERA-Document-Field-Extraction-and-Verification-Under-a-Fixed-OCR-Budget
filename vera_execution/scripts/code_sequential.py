"""Replay adaptive test ordering and execute fresh, strictly disjoint function checks."""
import hashlib
import itertools
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from code_transfer import FUN, SPECS, make


def mask_after(mask, passing):
    return tuple(a and bool(b) for a, b in zip(mask, passing))


def replay(task, training, order, adaptive=False):
    allowed = (True,) * 4
    available = list(order)
    history = []
    evaluations = 0
    while sum(allowed) > 1 and available:
        selected = available[0]
        if adaptive:
            comparable = [m for m in training if all(
                mask_after(before, m[:, j]) == after for j, before, after in history)]
            comparable = comparable or training
            def expected(tool):
                remaining = [sum(mask_after(allowed, m[:, tool])) for m in comparable]
                return sum(v > 1 for v in remaining), sum(remaining), order.index(tool)
            selected = min(available, key=expected)
        before = allowed
        evaluations += sum(allowed)
        allowed = mask_after(allowed, task[:, selected])
        history.append((selected, before, allowed))
        available.remove(selected)
    return len(history), evaluations, allowed, tuple(j for j, _, _ in history)


def new_inputs(task):
    k = task["k"]
    seen = {tuple(v) for v in task["public_inputs"] + task["evaluation_inputs"]}
    seed = int.from_bytes(hashlib.sha256(("sequential2026/" + task["id"]).encode()).digest()[:8], "big")
    rng = random.Random(seed)
    result = []
    for v in [[-k, k, 2*k], [k+1, k+1, k], [0, k, -k, 1]]:
        if tuple(v) not in seen:
            result.append(v)
            seen.add(tuple(v))
    while len(result) < 31:
        v = [rng.randrange(-7, 9) for _ in range(rng.randrange(0, 11))]
        if tuple(v) not in seen:
            result.append(v)
            seen.add(tuple(v))
    return result


def main():
    dest = Path(__file__).resolve().parents[1] / "results"
    regenerated = make(include_inputs=True)
    original = {r["id"]: r for r in map(json.loads, (dest / "code_tasks.jsonl").open())}
    assert all(all(t[k] == value for k, value in original[t["id"]].items()) for t in regenerated)
    groups = {s[0]: fn for s, fn in zip(SPECS, FUN)}
    train = [np.asarray(t["public"]) for t in regenerated if t["split"] == "fit"]
    test = [t for t in regenerated if t["split"] == "test"]
    permutation = list(itertools.permutations(range(3)))
    ranking = []
    for order in permutation:
        runs = [replay(task, [], order) for task in train]
        ranking.append((sum(v[0] for v in runs), sum(v[1] for v in runs), order))
    best = min(ranking)[2]
    pd.DataFrame([dict(order="".join(str(k+1) for k in o), questions=len(train),
                       calls=c, executions=e) for c,e,o in sorted(ranking)]).to_csv(dest/"code_order_fit.csv",index=False)
    details, new_labels = [], []
    for task in test:
        mask = np.asarray(task["public"])
        full = tuple(bool(i) for i in np.prod(mask, axis=1))
        fixed_cases = {"all_parallel": (3, 12, full, (0, 1, 2)),
                       "original_sequential": replay(mask, [], (0, 1, 2)),
                       "best_fixed_order": replay(mask, [], best),
                       "adaptive_history": replay(mask, train, best, True)}
        for method, (calls, units, survivors, order) in fixed_cases.items():
            assert survivors == full and any(survivors)
            details.append(dict(id=task["id"], family=task["family"], method=method, calls=calls,
                                executions=units, survivors=sum(survivors),
                                order="".join(str(j+1) for j in order)))
        private = new_inputs(task)
        public_set = {tuple(v) for v in task["public_inputs"]}
        previous_set = {tuple(v) for v in task["evaluation_inputs"]}
        fresh_set = {tuple(v) for v in private}
        assert len(fresh_set) == 31 and not fresh_set.intersection(public_set | previous_set)
        # Only the 24 local handwritten templates and their own deterministic distractors reach this code.
        fs = [eval("lambda v,k: "+code) for code in task["expr"]]
        gold = groups[task["family"]]
        truth = [gold(v,task["k"]) for v in private]
        passed = [sum(fn(v,task["k"]) == expected for v,expected in zip(private,truth)) for fn in fs]
        flags = [int(count == 31) for count in passed]
        new_labels.append(dict(id=task["id"],family=task["family"],public_overlap=sum(
            tuple(v) in public_set for v in task["evaluation_inputs"]),old_distinct=len(previous_set),
            choices_correct=sum(flags),old_labels=task["hidden"],new_labels=flags,
            candidate_pass_counts=passed,new_inputs=private))
    (dest/"code_fresh_checks.jsonl").write_text("".join(json.dumps(r)+"\n" for r in new_labels))
    detail = pd.DataFrame(details)
    detail.to_csv(dest/"code_sequential_rows.csv",index=False)
    stats = detail.groupby("method").agg(questions=("id","size"), average_queries=("calls","mean"),
        average_executions=("executions","mean"), total_calls=("calls","sum"),
        total_executions=("executions","sum"), unresolved_ties=("survivors",lambda z:(z>1).sum()))
    stats.to_csv(dest/"code_sequential_cost.csv")
    by_id = {t["id"]:t for t in new_labels}
    choices = pd.read_csv(dest/"code_predictions.csv")
    fresh = [by_id[row.id]["new_labels"]["ABCD".index(row.choice)] for row in choices.itertuples()]
    choices = choices.assign(fresh_pass=fresh)
    paired = choices.groupby(["seed","policy","gate"]).agg(n=("id","size"),original_correct=("correct","sum"),
                                                            fresh_correct=("fresh_pass","sum"))
    paired.to_csv(dest/"code_strict_holdout.csv")
    assert len(test)==128 and len(paired)==140 and paired.n.eq(128).all()


if __name__ == "__main__":
    main()
