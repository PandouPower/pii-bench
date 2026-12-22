"""Unit tests for the evaluation logic, metrics and rule resolution."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any

import pytest

from pii_bench.dataset import Entity, Sample
from pii_bench.evaluate import (
    ALL_RULES,
    PLACEHOLDER_PREFIX,
    PLACEHOLDER_RE,
    REGEX_RULES,
    compute_metrics,
    evaluate_samples,
    resolve_rules,
)


class FakeMasker:
    """Deterministic in-memory masker for testing the metric logic."""

    def __init__(self, patterns: list[tuple[str, str]] | None = None) -> None:
        # (regex pattern, entity type); applied in order.
        self.patterns = patterns or []
        self.sessions: dict[str, dict[str, str]] = {}
        self.cleared: list[str] = []

    def mask(self, text: str, session_id: str = "default") -> Any:
        mapping: dict[str, str] = {}
        counters: dict[str, int] = {}
        masked = text
        entities: list[dict[str, str]] = []
        for pattern, entity_type in self.patterns:
            prefix = PLACEHOLDER_PREFIX[entity_type]

            def _replace(match: re.Match[str], prefix: str = prefix) -> str:
                value = match.group(0)
                for placeholder, original in mapping.items():
                    if original == value:
                        return placeholder
                counters[prefix] = counters.get(prefix, 0) + 1
                placeholder = f"[{prefix}_{counters[prefix]}]"
                mapping[placeholder] = value
                entities.append({"type": entity_type, "placeholder": placeholder})
                return placeholder

            masked = re.sub(pattern, _replace, masked)
        self.sessions[session_id] = mapping
        return SimpleNamespace(text=masked, entities=entities)

    def restore(self, text: str, session_id: str = "default") -> str:
        mapping = self.sessions.get(session_id, {})
        return PLACEHOLDER_RE.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)

    def clear_session(self, session_id: str = "default") -> None:
        self.cleared.append(session_id)
        self.sessions.pop(session_id, None)


def _sample(sample_id: str, text: str, *entities: tuple[str, str]) -> Sample:
    return Sample(
        id=sample_id,
        text=text,
        entities=tuple(Entity(type=entity_type, value=value) for entity_type, value in entities),
    )


def _run(sample: Sample, patterns: list[tuple[str, str]] | None = None):
    masker = FakeMasker(patterns)
    report = evaluate_samples([sample], masker, config="test")
    return report, masker


def test_perfect_prediction_scores_one() -> None:
    sample = _sample("t1", "联系电话13812345678。", ("phone_cn", "13812345678"))
    report, masker = _run(sample, [(r"13812345678", "phone_cn")])

    assert report.overall.tp == 1
    assert report.overall.fp == 0
    assert report.overall.fn == 0
    assert report.overall.precision == 1.0
    assert report.overall.recall == 1.0
    assert report.overall.f1 == 1.0
    assert report.per_type["phone_cn"].tp == 1
    assert report.per_type["phone_cn"].f1 == 1.0
    assert report.per_type["email"].precision is None
    assert masker.cleared == ["bench-t1"]


def test_missed_entity_is_false_negative() -> None:
    sample = _sample("t2", "联系电话13812345678。", ("phone_cn", "13812345678"))
    report, _ = _run(sample, [])

    assert report.overall.tp == 0
    assert report.overall.fp == 0
    assert report.overall.fn == 1
    assert report.overall.precision is None
    assert report.overall.recall == 0.0
    assert report.overall.f1 is None
    assert report.per_type["phone_cn"].fn == 1
    assert [record.value for record in report.false_negatives()] == ["13812345678"]


def test_over_masking_is_false_positive() -> None:
    sample = _sample("t3", "请财务部核对报销单。")
    report, _ = _run(sample, [("财务部", "organization")])

    assert report.overall.tp == 0
    assert report.overall.fp == 1
    assert report.overall.fn == 0
    assert report.overall.precision == 0.0
    assert report.overall.recall is None
    assert report.overall.f1 is None
    assert report.per_type["organization"].fp == 1
    assert report.per_type["organization"].precision == 0.0
    [record] = report.false_positives()
    assert record.sample_id == "t3"
    assert record.value == "财务部"
    assert record.rule == "organization"
    assert record.placeholder == "[ORG_1]"


def test_mixed_precision_recall_f1() -> None:
    sample = _sample(
        "t4",
        "张三的电话是13812345678。",
        ("person_name", "张三"),
        ("phone_cn", "13812345678"),
    )
    report, _ = _run(
        sample,
        [(r"13812345678", "phone_cn"), ("电话", "location")],
    )

    assert report.overall.tp == 1
    assert report.overall.fp == 1
    assert report.overall.fn == 1
    assert report.overall.precision == pytest.approx(0.5)
    assert report.overall.recall == pytest.approx(0.5)
    assert report.overall.f1 == pytest.approx(0.5)
    assert report.per_type["phone_cn"].tp == 1
    assert report.per_type["phone_cn"].f1 == 1.0
    assert report.per_type["person_name"].fn == 1
    assert report.per_type["person_name"].recall == 0.0
    assert report.per_type["location"].fp == 1
    assert report.per_type["location"].precision == 0.0


def test_repeated_placeholder_counted_once_and_distinct_counted_separately() -> None:
    sample = _sample(
        "t5",
        "电话13812345678，再说一遍13812345678，备用13912345678。",
    )
    report, _ = _run(
        sample,
        [(r"13812345678", "phone_cn"), (r"13912345678", "phone_cn")],
    )

    assert report.overall.fp == 2
    assert [record.placeholder for record in report.false_positives()] == [
        "[PHONE_1]",
        "[PHONE_2]",
    ]


def test_repeated_mentions_require_every_occurrence_to_be_masked() -> None:
    sample = _sample(
        "t6",
        "电话13812345678，再说一遍13812345678。",
        ("phone_cn", "13812345678"),
    )
    # Only the first occurrence (followed by a comma) is masked.
    report, _ = _run(sample, [(r"13812345678(?=，)", "phone_cn")])

    assert report.overall.tp == 0
    assert report.overall.fn == 1
    assert report.results[0].masked_text == "电话[PHONE_1]，再说一遍13812345678。"
    assert report.overall.fp == 0


def test_hit_inside_larger_span_counts_tp_and_over_masked_fp() -> None:
    sample = _sample("t7", "张三先生来了。", ("person_name", "张三"))
    report, _ = _run(sample, [("张三先生", "person_name")])

    assert report.results[0].masked_text == "[PERSON_1]来了。"
    assert report.overall.tp == 1
    assert report.overall.fn == 0
    assert report.overall.fp == 1
    [record] = report.false_positives()
    assert record.value == "张三先生"
    assert record.rule == "person_name"


def test_unknown_placeholder_prefix_is_reported_as_unknown_rule() -> None:
    class RawMasker:
        def mask(self, text: str, session_id: str = "default") -> Any:
            return SimpleNamespace(text="编号[CUSTOM_9]", entities=[])

        def restore(self, text: str, session_id: str = "default") -> str:
            return text

    report = evaluate_samples([_sample("t8", "编号A1")], RawMasker())
    [record] = report.false_positives()
    assert record.rule == "unknown"
    assert record.value == "[CUSTOM_9]"
    assert report.overall.fp == 1
    assert report.per_type["unknown"].fp == 1
    assert "unknown" in report.to_dict()["per_type"]


def test_compute_metrics_edge_cases() -> None:
    nothing = compute_metrics("x", tp=0, fp=0, fn=0)
    assert (nothing.gold, nothing.precision, nothing.recall, nothing.f1) == (
        0,
        None,
        None,
        None,
    )

    all_missed = compute_metrics("x", tp=0, fp=0, fn=3)
    assert all_missed.precision is None
    assert all_missed.recall == 0.0
    assert all_missed.f1 is None

    all_wrong = compute_metrics("x", tp=0, fp=2, fn=0)
    assert all_wrong.precision == 0.0
    assert all_wrong.recall is None
    assert all_wrong.f1 is None

    zero_f1 = compute_metrics("x", tp=0, fp=2, fn=3)
    assert zero_f1.precision == 0.0
    assert zero_f1.recall == 0.0
    assert zero_f1.f1 == 0.0

    mixed = compute_metrics("x", tp=2, fp=1, fn=1)
    assert mixed.gold == 3
    assert mixed.precision == pytest.approx(2 / 3)
    assert mixed.recall == pytest.approx(2 / 3)
    assert mixed.f1 == pytest.approx(2 / 3)


def test_resolve_rules() -> None:
    assert resolve_rules("regex") == list(REGEX_RULES)
    assert resolve_rules("ALL") == list(ALL_RULES)
    assert resolve_rules("phone_cn,email") == ["email", "phone_cn"]
    assert resolve_rules("email, email") == ["email"]
    with pytest.raises(ValueError, match="unknown rule"):
        resolve_rules("phone_cn,passport")
    with pytest.raises(ValueError, match="comma-separated"):
        resolve_rules(" , ")


def test_report_to_dict_shape() -> None:
    sample = _sample("t9", "请财务部核对13812345678。", ("phone_cn", "13812345678"))
    report, _ = _run(sample, [(r"13812345678", "phone_cn"), ("财务部", "organization")])
    payload = report.to_dict()

    assert payload["meta"]["config"] == "test"
    assert payload["meta"]["dataset_size"] == 1
    assert payload["meta"]["negative_samples"] == 0
    assert payload["meta"]["gold_entities"] == 1
    assert payload["overall"]["tp"] == 1
    assert payload["overall"]["fp"] == 1
    assert payload["over_masked"] == {"total": 1, "by_rule": {"organization": 1}}
    assert payload["errors"]["false_negatives"] == []
    assert len(payload["errors"]["false_positives"]) == 1
    assert set(payload["per_type"]) == set(ALL_RULES)


def test_cli_writes_json_output(tmp_path, capsys) -> None:
    pytest.importorskip("pii_gateway.masker")
    from pii_bench.cli import main

    dataset_path = tmp_path / "mini.jsonl"
    rows = [
        {"id": "m1", "text": "电话13812345678，邮箱 test@example.com。",
         "entities": [
             {"type": "phone_cn", "value": "13812345678"},
             {"type": "email", "value": "test@example.com"},
         ]},
        {"id": "m2", "text": "订单号20231215001已发货。", "entities": []},
    ]
    dataset_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    output_path = tmp_path / "out.json"

    exit_code = main(
        ["--dataset", str(dataset_path), "--rules", "regex", "--output", str(output_path)]
    )

    assert exit_code == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["overall"]["tp"] == 2
    assert payload["overall"]["fp"] == 0
    assert payload["overall"]["fn"] == 0
    assert payload["overall"]["f1"] == 1.0
    assert payload["meta"]["dataset_size"] == 2
    assert payload["meta"]["dataset_sha256"]
    stdout = capsys.readouterr().out
    assert "整体指标" in stdout
    assert "分类型指标" in stdout

    assert main(["--rules", "no_such_rule"]) == 2
