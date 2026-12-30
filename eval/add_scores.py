"""Copy the scores from the scoring page into eval/video_outputs.csv.

python eval/add_scores.py scores.txt
"""
import re
import sys
from pathlib import Path

import pandas as pd

from make_score_page import run_code


def add(out, text):
    code = re.search(r"^run (\w+)$", text, re.M)
    if not code or code.group(1) != run_code(out):
        raise SystemExit("These scores belong to a different run.")
    scores = {(q, v): int(s) for q, v, s in re.findall(r"^(\w+) \| (\w+) \| ([012])\b", text, re.M)}
    missing = [f"{q} {v}" for q, v in zip(out.query_id, out.variant) if (q, v) not in scores]
    if missing:
        raise SystemExit("No score yet for: " + ", ".join(missing))
    out["human"] = [scores[k] for k in zip(out.query_id, out.variant)]
    return out


if __name__ == "__main__":
    path = Path(__file__).parent / "video_outputs.csv"
    add(pd.read_csv(path), Path(sys.argv[1]).read_text(encoding="utf-8")).to_csv(path, index=False)
    print("saved to", path)
