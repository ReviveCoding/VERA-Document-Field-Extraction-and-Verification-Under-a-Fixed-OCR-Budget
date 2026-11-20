"""Score the registered exploratory 2-by-2 on the same answered questions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from doc_score import interval, scores


def main():
    root = Path(__file__).resolve().parents[1]
    results = root / "results"
    manifest = pd.read_json(results / "doc_manifest.jsonl", lines=True)
    test = manifest.loc[manifest.split == "test"].set_index("id")
    reference = json.loads((root / "data" / "gold.json").read_text())
    names = ["global_repeated_5", "detail_2x2_global", "global_repeated_5_ocr", "detail_2x2_global_ocr"]
    scores_by_arm = {}
    cells = []
    paired = []
    groups = test.group.to_numpy()
    for file in ["doc_detail_predictions.jsonl", "doc_detail_ocr_predictions.jsonl"]:
        for arm, predictions in pd.read_json(results / file, lines=True).groupby("arm"):
            arm_data = predictions.set_index("id")
            assert len(arm_data) == len(test) == 200 and arm_data.index.is_unique
            assert set(arm_data.index) == set(test.index)
            aligned = arm_data.loc[test.index]
            assert aligned.group.equals(test.group)
            raw = [scores(str(ans), reference[item]) for item, ans in aligned.answer.items()]
            values = np.asarray(raw)
            scores_by_arm[arm] = values
            cells.append(dict(arm=arm, questions=len(aligned), groups=test.group.nunique(),
                              correct=int(values[:, 0].sum()), em=values[:, 0].mean(),
                              anls=values[:, 1].mean(), allocated_decode_s=(aligned.batch_s/aligned.batch_n).sum()))
    assert set(scores_by_arm) == set(names)
    cells = pd.DataFrame(cells).set_index("arm").loc[names]
    earlier = pd.read_csv(results / "doc_detail_full_pairs.csv")
    earlier = earlier.loc[(earlier.base == names[0]) & (earlier.target == names[1])].iloc[0]
    assert cells.loc[names[0], "correct"] == earlier.base_correct
    assert cells.loc[names[1], "correct"] == earlier.new_correct
    cells.to_csv(results / "doc_detail_ocr_cells.csv")
    for before, after in [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3)]:
        base, target = names[before], names[after]
        change = scores_by_arm[target] - scores_by_arm[base]
        em = change[:, 0]
        lo, hi = interval(em, groups)
        paired.append(dict(base=base, target=target, n=len(em), groups=test.group.nunique(),
                           base_correct=cells.loc[base, "correct"], new_correct=cells.loc[target, "correct"],
                           repairs=int((em > 0).sum()), harms=int((em < 0).sum()), em_delta=em.mean(),
                           lo=lo, hi=hi, anls_delta=change[:, 1].mean()))
    pd.DataFrame(paired).to_csv(results / "doc_detail_ocr_pairs.csv", index=False)
    contrast = (scores_by_arm[names[3]] - scores_by_arm[names[1]]
                - scores_by_arm[names[2]] + scores_by_arm[names[0]])
    rows = []
    for idx, metric in enumerate(["em", "anls"]):
        change = contrast[:, idx]
        lo, hi = interval(change, groups)
        rows.append(dict(metric=metric, n=len(test), groups=test.group.nunique(),
                         interaction=change.mean(), lo=lo, hi=hi))
    pd.DataFrame(rows).to_csv(results / "doc_detail_ocr_interaction.csv", index=False)
    item_scores = test[["group"]].copy()
    for arm in names:
        item_scores[arm + "_em"] = scores_by_arm[arm][:, 0].astype(int)
        item_scores[arm + "_anls"] = scores_by_arm[arm][:, 1]
    item_scores["em_interaction"] = contrast[:, 0]
    item_scores.to_csv(results / "doc_detail_ocr_scored.csv")
    primary = pd.read_csv(results / "doc_scored.csv")
    contextual = []
    for baseline in ["V", "VO"]:
        old = primary.loc[(primary.split == "test") & (primary.arm == baseline)].set_index("id").loc[test.index]
        diff = scores_by_arm[names[3]][:, 0] - old.em.to_numpy()
        lo,hi = interval(diff,groups)
        contextual.append(dict(base=baseline, target=names[3], n=len(diff), groups=test.group.nunique(),
                               base_correct=int(old.em.sum()), new_correct=cells.loc[names[3],"correct"],
                               repair=int((diff>0).sum()), harm=int((diff<0).sum()), em_delta=diff.mean(),lo=lo,hi=hi))
    pd.DataFrame(contextual).to_csv(results/"doc_detail_ocr_single_baselines.csv",index=False)


if __name__ == "__main__":
    main()
