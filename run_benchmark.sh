#!/usr/bin/env bash
# Run pii-bench with the "regex" and "all" rule configurations, save the JSON
# reports under results/, and print a side-by-side comparison table.
#
# pii-gateway is expected next to this repository:
#   ../pii-gateway/src
# Override the interpreter with PYTHON=... and the gateway path with
# PII_GATEWAY_SRC=...
set -euo pipefail

cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
PII_GATEWAY_SRC="${PII_GATEWAY_SRC:-../pii-gateway/src}"
export PYTHONPATH="${PII_GATEWAY_SRC}${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p results

"$PYTHON" evaluate.py --dataset data/dataset.jsonl --rules regex --output results/regex.json
echo
"$PYTHON" evaluate.py --dataset data/dataset.jsonl --rules all --output results/all.json

"$PYTHON" - <<'PY'
from __future__ import annotations

import json
from pathlib import Path


def fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}"


reports = {
    name: json.loads(Path(f"results/{name}.json").read_text(encoding="utf-8"))
    for name in ("regex", "all")
}

print("\n## 配置对比（整体 micro）\n")
print("| Config | TP | FP | FN | Precision | Recall | F1 |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
for name, report in reports.items():
    o = report["overall"]
    print(
        f"| {name} | {o['tp']} | {o['fp']} | {o['fn']} | "
        f"{fmt(o['precision'])} | {fmt(o['recall'])} | {fmt(o['f1'])} |"
    )

print("\n## 分类型 Recall 对比\n")
print("| Type | regex Recall | all Recall | all FP |")
print("| --- | ---: | ---: | ---: |")
for rule in reports["regex"]["per_type"]:
    r = reports["regex"]["per_type"][rule]
    a = reports["all"]["per_type"][rule]
    print(f"| {rule} | {fmt(r['recall'])} | {fmt(a['recall'])} | {a['fp']} |")

print("\n## over_masked 按规则分布\n")
print("| Config | total | by_rule |")
print("| --- | ---: | --- |")
for name, report in reports.items():
    over = report["over_masked"]
    by_rule = ", ".join(f"{k}={v}" for k, v in over["by_rule"].items()) or "—"
    print(f"| {name} | {over['total']} | {by_rule} |")
PY
