"""Course metrics from eval/video_outputs.csv -> eval/video_results.csv"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent


def ids(cell):
    return [x.strip() for x in str(cell).split(",") if x.strip()]


def recall(row, k):
    got, correct = ids(row.retrieved)[:k], ids(row.relevant_ids)
    return sum(x in got for x in correct) / len(correct)


def reciprocal_rank(row):
    correct = set(ids(row.relevant_ids))
    return next((1 / n for n, x in enumerate(ids(row.retrieved)[:10], 1) if x in correct), 0)


def summarise(rows):
    rows = rows.copy()
    for k in (1, 5, 10):
        rows[f"R@{k}"] = rows.apply(recall, axis=1, k=k)
    rows["RR"] = rows.apply(reciprocal_rank, axis=1)
    table = []
    for variant, g in rows.groupby("variant"):
        cross = g[g.cross_modal.str.lower() == "yes"]
        both = g.dropna(subset=["judge", "human"])
        table.append({
            "run": f"video, {variant}", "queries": len(g),
            "Recall@1": g["R@1"].mean(), "Recall@5": g["R@5"].mean(), "Recall@10": g["R@10"].mean(),
            "MRR@10": g["RR"].mean(), "Cross-modal R@10": cross["R@10"].mean(),
            "Faithfulness judge": g.judge.mean(), "Faithfulness human": g.human.mean(),
            "Judge-human agreement": (both.judge == both.human).mean() if len(both) else None,
            "Median latency ms": g.latency_ms.median()})
    return pd.DataFrame(table).round(3)


if __name__ == "__main__":
    result = summarise(pd.read_csv(HERE / "video_outputs.csv"))
    result.to_csv(HERE / "video_results.csv", index=False)
    print(result.T.to_string(header=False))
