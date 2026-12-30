"""Recompute headline metrics from published aggregates with the standard library."""

import csv
import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(label, actual, expected):
    if not isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"{label}: calculated {actual}, recorded {expected}")


def verify_classification():
    saved = json.loads((ROOT / "torch/results/nlp_recorded_metrics.json").read_text(encoding="utf-8"))
    labels = saved["labels"]
    for model, split in (("mps", "validation"), ("trainer", "test")):
        report = saved[model][split]
        matrix = report["confusion_matrix"]
        if len(matrix) != len(labels) or any(len(row) != len(labels) for row in matrix):
            raise ValueError("Matrix dimensions must match the labels")
        total = sum(map(sum, matrix))
        correct = sum(row[i] for i, row in enumerate(matrix))
        check("samples", total, report["samples"])
        check("correct", correct, report["correct"])
        check("accuracy", correct / total, report["accuracy"])
        f1 = []
        for i, label in enumerate(labels):
            predicted = sum(row[i] for row in matrix)
            score = 2 * matrix[i][i] / (sum(matrix[i]) + predicted)
            check(label, score, report["class_f1"][label])
            f1.append(score)
        macro = sum(f1) / len(f1)
        check("macro F1", macro, report["macro_f1"])
        print(f"{model} {split} | {correct}/{total} | Macro F1 {macro:.4f}")
        if model == "trainer":
            a, b = labels.index("사실형"), labels.index("추론형")
            errors = total - correct
            pair = matrix[a][b] + matrix[b][a]
            print(f"사실형 ↔ 추론형 | {pair}/{errors} errors ({pair/errors:.1%})")
            print(f"추론형 | precision {matrix[b][b]/sum(row[b] for row in matrix):.1%} "
                  f"| recall {matrix[b][b]/sum(matrix[b]):.1%}")


def verify_prices():
    folder = ROOT / "analysis/results"
    summary = json.loads((folder / "oil_price_summary.json").read_text(encoding="utf-8"))
    with (folder / "regional_mean_prices.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    regions = {row["region"]: row for row in rows}
    check("unique regions", len(regions), len(rows))
    check("regions", len(regions), summary["regions"])
    stations = sum(int(row["station_count"]) for row in rows)
    check("stations", stations, summary["stations"])
    check("2019 station-days", stations * 365, summary["observations"])
    for name, key in (("서울 강남구", "gangnam"), ("서울 강서구", "gangseo")):
        check(name, int(regions[name]["station_count"]), summary[key + "_stations"])
        check(name, float(regions[name]["mean_gasoline"]), summary[key + "_mean"])
    gap = summary["gangnam_mean"] - summary["gangseo_mean"]
    print(f"{len(regions)}개 구 | {stations}곳 | 강남구 − 강서구 {gap:.2f}원/L")


if __name__ == "__main__":
    verify_classification()
    verify_prices()
