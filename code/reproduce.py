"""Verify public input files and reproduce the tables, summary and figures."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from analysis import run


def verify(root):
    with Path(__file__).with_name("inputs.csv").open(encoding="utf-8", newline="") as f:
        manifest = list(csv.DictReader(f))
    if len(manifest) != 12:
        raise ValueError("The manifest should describe 12 public files")
    missing = []
    for item in manifest:
        file = root / item["filename"]
        if not file.is_file():
            missing.append(file.name)
            continue
        with file.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if file.stat().st_size != int(item["bytes"]) or digest != item["sha256"]:
            raise ValueError(f"Different source file: {file.name}. Check the NHANES release.")
    if missing:
        raise FileNotFoundError("See code/inputs.csv for " + ", ".join(missing))


def serial(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def check(value, reference, path="root"):
    if isinstance(reference, dict):
        if not isinstance(value, dict) or value.keys() != reference.keys():
            raise ValueError("Different fields at " + path)
        for k, v in reference.items():
            check(value[k], v, f"{path}.{k}")
    elif isinstance(reference, list):
        if not isinstance(value, list) or len(value) != len(reference):
            raise ValueError("Different array size at " + path)
        for i, v in enumerate(reference):
            check(value[i], v, f"{path}[{i}]")
    else:
        np.testing.assert_allclose(value, reference, rtol=0, atol=1e-9, err_msg=path)


def write_results(dest, s):
    dest.mkdir()
    with (dest / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(s, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")

    def table(name, fields, rows):
        with (dest / f"{name}.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(fields)
            writer.writerows(rows)

    table("table_1", ["strategy", "volume", "peak"],
          [["A", "individual", "individual"], ["B", "individual", "shared"],
           ["C", "shared", "individual"], ["D", "shared", "shared"]])
    table("table_2", ["sample", *s["characteristics"]["overall"]],
          [[k, *row.values()] for k, row in s["characteristics"].items()])
    table("table_3", ["strategy_or_contrast", "measure", "estimate", "lower", "upper"],
          [[k, measure, *triple] for k, measures in s["primary"].items()
           for measure, triple in measures.items()])
    table("table_4", ["sample", "n", "mean_A", "mean_B", "p95_A", "p95_B",
                      "delta_p95", "lower", "upper"],
          [[k, row["n"], *row["mean_abs"], *row["p95"], *row["delta_p95"]]
           for k, row in s["volume"].items()])
    t = s["upper_tail"]
    rows = []
    for j, key in enumerate("AB"):
        ref = s["agreement"][key]
        for col in ("quartile_1", "quartile_2"):
            rows.append([key, col, ref[col], "", ""])
        for pair, vals in t["alternative"].items():
            rows.append([key, "over_20_in_upper_tail_"+pair, vals[j], "", ""])
    for key in ("A", "B", "B-A"):
        rows.extend([[key, "retention_relative", *s["primary"][key]["retention_relative"]],
                     [key, "retention_fixed", *s["fixed"][key]],
                     [key, "over_20_in_upper_tail", *t[key if key != "B-A" else "difference"]]])
    table("table_5", ["strategy_or_contrast", "measure", "estimate", "lower", "upper"], rows)
    table("table_6", s["simulation"][0].keys(), [r.values() for r in s["simulation"]])
    table("table_7", ["analysis", "rho_A", "rho_B", "B_minus_A"],
          [[k, *row] for k, row in s["sensitivity"].items()])
    table("figure_2", ["strategy", "first_pair", "Q1", "Q2", "Q3", "Q4"],
          [[k, f"Q{i+1}", *row] for k, matrix in s["transitions"].items()
           for i, row in enumerate(matrix)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True, help="Directory with the 12 NHANES files")
    p.add_argument("--output", type=Path, required=True, help="A NEW output directory")
    p.add_argument("--compare", type=Path, help="Check every number against a previous summary.json")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--no-figures", action="store_true")
    mode.add_argument("--english-only", action="store_true")
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new output directory. Existing directories are left untouched.")
    verify(args.inputs)
    summary, scores = run(args.inputs)
    summary = json.loads(json.dumps(summary, default=serial, allow_nan=False))
    if args.compare:
        with args.compare.open(encoding="utf-8") as f:
            check(summary, json.load(f))
        print("All numerical entries agree within 1e-9.")
    args.output.mkdir(parents=True, exist_ok=False)
    write_results(args.output / "results", summary)
    if not args.no_figures:
        with tempfile.TemporaryDirectory() as config:
            os.environ.setdefault("MPLCONFIGDIR", config)
            from figures import save_all
            dst = args.output / "figures"
            dst.mkdir()
            save_all(dst, summary, scores, args.english_only)
    print("Completed.", summary["flow"])


if __name__ == "__main__":
    main()
