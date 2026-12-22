"""Command line interface for pii-bench."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pii_bench.dataset import DatasetFormatError, load_dataset, validate_samples
from pii_bench.evaluate import (
    PLACEHOLDER_RE,
    EvalReport,
    evaluate_samples,
    resolve_rules,
)

DEFAULT_DATASET = Path(__file__).resolve().parents[2] / "data" / "dataset.jsonl"


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_gateway_masker(rules: list[str]) -> tuple[Any, re.Pattern[str]]:
    """Import ``pii_gateway.masker.Masker`` lazily so the core stays dependency-free."""
    try:
        from pii_gateway.masker import PLACEHOLDER_RE as gateway_placeholder_re
        from pii_gateway.masker import Masker
    except ImportError as exc:
        raise RuntimeError(
            "无法导入 pii_gateway.masker。请把 pii-gateway 的 src 目录加入 PYTHONPATH，例如："
            "PYTHONPATH=../pii-gateway/src python evaluate.py"
        ) from exc
    return Masker(rules=rules), gateway_placeholder_re


def render_overall_table(report: EvalReport) -> str:
    """Render the micro-averaged metrics as a markdown table."""
    overall = report.overall
    lines = [
        "## 整体指标（micro）",
        "",
        "| Config | Gold | TP | FP | FN | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| {report.config} | {overall.gold} | {overall.tp} | {overall.fp} | "
            f"{overall.fn} | {_fmt(overall.precision)} | {_fmt(overall.recall)} | "
            f"{_fmt(overall.f1)} |"
        ),
    ]
    return "\n".join(lines)


def render_per_type_table(report: EvalReport) -> str:
    """Render per-type metrics as a markdown table.

    Gold entities are grouped by their gold type. Over-masked placeholders have
    no gold type, so their FP is attributed to the rule that produced them.
    """
    lines = [
        "## 分类型指标",
        "",
        "| Type | Gold | TP | FP | FN | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rule, metrics in report.per_type.items():
        lines.append(
            f"| {rule} | {metrics.gold} | {metrics.tp} | {metrics.fp} | {metrics.fn} | "
            f"{_fmt(metrics.precision)} | {_fmt(metrics.recall)} | {_fmt(metrics.f1)} |"
        )
    return "\n".join(lines)


def print_errors(report: EvalReport, limit: int) -> None:
    """Print up to ``limit`` false negatives and false positives."""
    if limit <= 0:
        return
    false_negatives = report.false_negatives()
    false_positives = report.false_positives()

    print(f"\n## 漏检样例（显示 {min(limit, len(false_negatives))} / {len(false_negatives)} 条）")
    for record in false_negatives[:limit]:
        print(f"- {record.sample_id} [{record.type}] {record.value}")
        print(f"  原文：{record.text}")
        print(f"  脱敏：{record.masked_text}")

    print(f"\n## 误报样例（显示 {min(limit, len(false_positives))} / {len(false_positives)} 条）")
    for record in false_positives[:limit]:
        print(f"- {record.sample_id} [{record.rule}] {record.value}（占位符 {record.placeholder}）")
        print(f"  原文：{record.text}")
        print(f"  脱敏：{record.masked_text}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pii-bench",
        description="在中文 PII 合成评测集上评测 pii-gateway 的 Masker。",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="评测集 JSONL 路径（默认：仓库根目录 data/dataset.jsonl）",
    )
    parser.add_argument(
        "--rules",
        default="all",
        help="规则配置：regex（5 个正则规则）/ all（全部 8 个）/ 逗号分隔的规则名",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="把完整结果写入该 JSON 路径（可选）",
    )
    parser.add_argument(
        "--show-errors",
        type=int,
        default=0,
        metavar="N",
        help="打印前 N 条漏检和误报样例（默认 0）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        rules = resolve_rules(args.rules)
    except ValueError as exc:
        print(f"规则配置错误：{exc}", file=sys.stderr)
        return 2

    dataset_path: Path = args.dataset if args.dataset is not None else DEFAULT_DATASET
    try:
        samples = load_dataset(dataset_path)
    except DatasetFormatError as exc:
        print(f"数据集格式错误：{exc}", file=sys.stderr)
        return 1
    errors = validate_samples(samples)
    if errors:
        print("数据集校验失败：", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    try:
        masker, placeholder_re = load_gateway_masker(rules)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    config = args.rules.strip() or "all"
    report = evaluate_samples(
        samples,
        masker,
        config=config,
        enabled_rules=rules,
        placeholder_re=placeholder_re if placeholder_re is not None else PLACEHOLDER_RE,
    )

    print(
        f"数据集：{report.dataset_size} 条（负样本 {report.negative_samples} 条，"
        f"gold 实体 {report.gold_entities} 个）；配置：{config}（启用规则：{', '.join(rules)}）\n"
    )
    print(render_overall_table(report))
    print()
    print(render_per_type_table(report))
    over_masked = report.overall.fp
    by_rule = ", ".join(
        f"{rule}={metrics.fp}" for rule, metrics in report.per_type.items() if metrics.fp
    )
    detail = f"（{by_rule}）" if by_rule else ""
    print(f"\nover_masked（误打码占位符总数）：{over_masked}{detail}")
    print_errors(report, args.show_errors)

    if args.output is not None:
        payload = report.to_dict()
        payload["meta"].update(
            {
                "dataset": dataset_path.as_posix(),
                "dataset_sha256": _sha256(dataset_path),
                "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\n结果已写入 {args.output}")
    return 0
