"""Small CSV helpers (tables as lists of dicts), used instead of pandas."""
import csv
import math
import os

import numpy as np


def _typed(values):
    """Convert a column to int, float or leave it as text."""
    try:
        return [int(v) for v in values]
    except ValueError:
        pass
    try:
        return [float(v) if v != "" else math.nan for v in values]
    except ValueError:
        return values


def read_csv(path):
    """Load a CSV as a list of dicts. A missing or empty file gives an empty list."""
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        names = reader.fieldnames or []
    columns = {n: _typed([r[n] for r in rows]) for n in names}
    return [{n: columns[n][i] for n in names} for i in range(len(rows))]


def _cell(v):
    """Format one value for CSV."""
    if v is None or (isinstance(v, (float, np.floating)) and math.isnan(v)):
        return ""
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    return str(v)


def write_csv(path, rows, columns=None):
    """Write a list of dicts as a CSV. The columns default to every key, in first-seen order."""
    if columns is None:
        columns = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        if columns:
            w.writerow(columns)
        else:
            f.write("\n")
        for r in rows:
            w.writerow([_cell(r.get(c)) for c in columns])


def mean(values):
    """Average of the values, skipping NaN. NaN if there is nothing to average."""
    vals = [v for v in values if not (isinstance(v, float) and math.isnan(v))]
    return float(sum(vals) / len(vals)) if vals else math.nan


def calibration_table(p, y, edges, include_lowest=False):
    """Calibration table: mean prediction, observed rate and count per (a, b] bin."""
    edges = list(edges)
    if include_lowest:
        edges[0] -= 0.001
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        idx = [i for i, v in enumerate(p) if lo < v <= hi]
        if idx:
            out.append({"bin": f"({round(lo, 3)}, {round(hi, 3)}]",
                        "predicted": mean([p[i] for i in idx]),
                        "observed": mean([y[i] for i in idx]), "n": len(idx)})
    return out
