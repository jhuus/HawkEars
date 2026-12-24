"""Build the versioned Canadian lookup from the EBD_relSep-2024 checklist summary.

Input directory contains checklists.sqlite, terms_of_use.txt and recommended_citation.txt.
Only derived contrasts and a support mask ship with the application.
"""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
from scipy.special import logit


def build(source, output):
    with closing(
        sqlite3.connect(
            (source / "checklists.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        codes = [r[0] for r in db.execute("SELECT code FROM species ORDER BY code")]
        if len(codes) != 383:
            raise ValueError("Expected the Canadian 383-bird snapshot")
        index = {c: i for i, c in enumerate(codes)}
        contrasts, supports = [], []
        for subset in ["all", *(f"month_{i:02d}" for i in range(1, 13))]:

            def rows(table, columns):
                return db.execute(
                    f"SELECT {columns} FROM {table} WHERE region='Both' AND subset=?",
                    (subset,),
                )

            (total,) = rows("samples", "checklists").fetchone()
            counts = dict(rows("marginal", "code,hits"))
            hits = np.array([counts[c] for c in codes], dtype=float)
            joint = np.full((len(codes), len(codes)), -1.0)
            for a, b, count in rows("pairs", "a,b,joint"):
                i, j = index[a], index[b]
                joint[i, j] = joint[j, i] = count
            np.fill_diagonal(joint, hits)
            if (joint < 0).any() or (joint > hits).any() or (hits > total).any():
                raise ValueError(f"Missing or invalid checklist counts in {subset}")
            # p[j] is the reporting rate of bird j across all checklists in
            # this period. q[i, j] is its rate on lists containing bird i.
            # Adding 500 hypothetical lists at the usual rate p[j] prevents
            # rare companions from producing extreme estimates on little data.
            p = (hits + 0.5) / (total + 1)
            q = (joint + 500 * p) / (hits[:, None] + 500)
            supported = hits >= 100

            def bounded(values):
                values[~supported, :] = 0
                values[:, ~supported] = 0
                np.fill_diagonal(values, 0)
                return np.clip(values, -3, 3).astype(np.float32)

            # The minute check uses changes in log odds. The soundalike
            # resolver compares annual log rate ratios (lift) across birds.
            # Both are zero for a candidate reported at its usual rate.
            contrasts.append(bounded(logit(q) - logit(p)))
            supports.append(supported)
            if subset == "all":
                lift = bounded(np.log(q / p))
    output.mkdir(exist_ok=True, parents=True)
    for name in ("terms_of_use.txt", "recommended_citation.txt"):
        text = (source / name).read_text(encoding="utf-8")
        (output / name).write_text(text.rstrip() + "\n", encoding="utf-8")
    np.savez_compressed(
        output / "community.npz",
        version=1,
        codes=codes,
        contrast=contrasts,
        supported=supports,
        lift=lift,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.source, args.output)
