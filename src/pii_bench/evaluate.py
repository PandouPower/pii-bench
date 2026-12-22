"""Core evaluation logic and metrics for pii-bench.

Metric definitions (value-based, gold carries values rather than spans):

* Hit (TP): a gold entity's ``value`` no longer appears anywhere in the masked
  text. This also counts as a hit when the value was masked as part of a larger
  span. If the same value occurs several times in the text, it is only a hit
  when every occurrence is gone.
* Miss (FN): a gold entity's ``value`` still appears in the masked text.
* False positive (FP / over-masked): a distinct placeholder that appears in the
  masked text whose restored original value is not one of the sample's gold
  values. Each distinct placeholder is counted once per sample. FPs have no
  gold type, so they are attributed to the rule that produced the placeholder
  (derived from the placeholder prefix, e.g. ``[LOCATION_1]`` -> ``location``)
  for the per-type table, and reported together as ``over_masked``.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Protocol

from pii_bench.dataset import ENTITY_TYPES, Sample

REGEX_RULES: tuple[str, ...] = (
    "email",
    "id_card_cn",
    "bank_card",
    "license_plate",
    "phone_cn",
)
NER_RULES: tuple[str, ...] = ("person_name", "organization", "location")
ALL_RULES: tuple[str, ...] = REGEX_RULES + NER_RULES

PLACEHOLDER_PREFIX: dict[str, str] = {
    "email": "EMAIL",
    "id_card_cn": "ID_CARD",
    "bank_card": "BANK_CARD",
    "license_plate": "PLATE",
    "phone_cn": "PHONE",
    "person_name": "PERSON",
    "organization": "ORG",
    "location": "LOCATION",
}
PREFIX_TO_TYPE: dict[str, str] = {prefix: name for name, prefix in PLACEHOLDER_PREFIX.items()}

# Same pattern as ``pii_gateway.masker.PLACEHOLDER_RE``. The CLI passes the
# gateway's own compiled pattern when the real masker is used.
PLACEHOLDER_RE = re.compile(r"\[([A-Z][A-Z0-9_]*)_(\d+)\]")


class MaskerLike(Protocol):
    """Minimal interface pii-bench needs from a masker."""

    def mask(self, text: str, session_id: str = "default") -> Any: ...

    def restore(self, text: str, session_id: str = "default") -> str: ...


def resolve_rules(spec: str) -> list[str]:
    """Resolve ``regex`` / ``all`` / comma-separated rule names to a rule list."""
    key = spec.strip().lower()
    if key == "regex":
        return list(REGEX_RULES)
    if key == "all":
        return list(ALL_RULES)
    names = [part.strip() for part in spec.split(",") if part.strip()]
    if not names:
        raise ValueError("rules must be 'regex', 'all' or a comma-separated list of rule names")
    unknown = [name for name in names if name not in ALL_RULES]
    if unknown:
        raise ValueError(
            f"unknown rule(s): {', '.join(unknown)}; available: {', '.join(ALL_RULES)}"
        )
    return [rule for rule in ALL_RULES if rule in names]


@dataclass(frozen=True)
class EntityRecord:
    """A gold entity that was either hit (TP) or missed (FN)."""

    sample_id: str
    type: str
    value: str
    text: str
    masked_text: str

    def to_dict(self) -> dict[str, str]:
        return {
            "sample_id": self.sample_id,
            "type": self.type,
            "value": self.value,
            "text": self.text,
            "masked_text": self.masked_text,
        }


@dataclass(frozen=True)
class FalsePositiveRecord:
    """An over-masked placeholder that does not correspond to any gold value."""

    sample_id: str
    placeholder: str
    value: str
    rule: str
    text: str
    masked_text: str

    def to_dict(self) -> dict[str, str]:
        return {
            "sample_id": self.sample_id,
            "placeholder": self.placeholder,
            "value": self.value,
            "rule": self.rule,
            "text": self.text,
            "masked_text": self.masked_text,
        }


@dataclass
class SampleResult:
    """Per-sample evaluation outcome."""

    sample_id: str
    text: str
    masked_text: str
    tp: list[EntityRecord] = field(default_factory=list)
    fn: list[EntityRecord] = field(default_factory=list)
    fp: list[FalsePositiveRecord] = field(default_factory=list)


@dataclass(frozen=True)
class Metrics:
    """TP / FP / FN counts and derived metrics for one rule or the micro average."""

    rule: str
    gold: int
    tp: int
    fp: int
    fn: int
    precision: float | None
    recall: float | None
    f1: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "gold": self.gold,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }


def _safe_div(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def compute_metrics(rule: str, tp: int, fp: int, fn: int) -> Metrics:
    """Build metrics from raw counts. Undefined ratios are returned as ``None``."""
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return Metrics(
        rule=rule,
        gold=tp + fn,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
    )


@dataclass
class EvalReport:
    """Full result of evaluating one rule configuration on one dataset."""

    config: str
    enabled_rules: list[str]
    dataset_size: int
    negative_samples: int
    gold_entities: int
    overall: Metrics
    per_type: dict[str, Metrics]
    results: list[SampleResult]

    def false_negatives(self) -> list[EntityRecord]:
        return [record for result in self.results for record in result.fn]

    def false_positives(self) -> list[FalsePositiveRecord]:
        return [record for result in self.results for record in result.fp]

    def to_dict(self) -> dict[str, Any]:
        false_negatives = [record.to_dict() for record in self.false_negatives()]
        false_positives = [record.to_dict() for record in self.false_positives()]
        over_masked_by_rule = {
            rule: metrics.fp for rule, metrics in self.per_type.items() if metrics.fp
        }
        return {
            "meta": {
                "config": self.config,
                "enabled_rules": self.enabled_rules,
                "dataset_size": self.dataset_size,
                "negative_samples": self.negative_samples,
                "gold_entities": self.gold_entities,
            },
            "overall": self.overall.to_dict(),
            "per_type": {rule: metrics.to_dict() for rule, metrics in self.per_type.items()},
            "over_masked": {
                "total": self.overall.fp,
                "by_rule": over_masked_by_rule,
            },
            "errors": {
                "false_negatives": false_negatives,
                "false_positives": false_positives,
            },
        }


def evaluate_sample(
    sample: Sample,
    masker: MaskerLike,
    placeholder_re: re.Pattern[str] = PLACEHOLDER_RE,
) -> SampleResult:
    """Mask one sample in a fresh session and compare with its gold entities."""
    session_id = f"bench-{sample.id}"
    masked_text = masker.mask(sample.text, session_id).text
    gold_values = {entity.value for entity in sample.entities}

    result = SampleResult(sample_id=sample.id, text=sample.text, masked_text=masked_text)
    for entity in sample.entities:
        record = EntityRecord(
            sample_id=sample.id,
            type=entity.type,
            value=entity.value,
            text=sample.text,
            masked_text=masked_text,
        )
        if entity.value in masked_text:
            result.fn.append(record)
        else:
            result.tp.append(record)

    seen_placeholders: set[str] = set()
    for match in placeholder_re.finditer(masked_text):
        placeholder = match.group(0)
        if placeholder in seen_placeholders:
            continue
        seen_placeholders.add(placeholder)
        restored = masker.restore(placeholder, session_id)
        if restored in gold_values:
            continue
        rule = PREFIX_TO_TYPE.get(match.group(1), "unknown")
        result.fp.append(
            FalsePositiveRecord(
                sample_id=sample.id,
                placeholder=placeholder,
                value=restored,
                rule=rule,
                text=sample.text,
                masked_text=masked_text,
            )
        )

    clear_session = getattr(masker, "clear_session", None)
    if callable(clear_session):
        clear_session(session_id)
    return result


def evaluate_samples(
    samples: list[Sample],
    masker: MaskerLike,
    *,
    config: str = "custom",
    enabled_rules: list[str] | None = None,
    placeholder_re: re.Pattern[str] = PLACEHOLDER_RE,
) -> EvalReport:
    """Evaluate ``masker`` on ``samples`` and aggregate TP / FP / FN."""
    results = [
        evaluate_sample(sample, masker, placeholder_re=placeholder_re) for sample in samples
    ]

    gold_counts: Counter[str] = Counter()
    tp_counts: Counter[str] = Counter()
    fn_counts: Counter[str] = Counter()
    fp_counts: Counter[str] = Counter()
    for result in results:
        for record in result.tp:
            gold_counts[record.type] += 1
            tp_counts[record.type] += 1
        for record in result.fn:
            gold_counts[record.type] += 1
            fn_counts[record.type] += 1
        for record in result.fp:
            fp_counts[record.rule] += 1

    extra_rules = sorted(rule for rule in fp_counts if rule not in ENTITY_TYPES)
    per_type = {
        rule: compute_metrics(rule, tp_counts[rule], fp_counts[rule], fn_counts[rule])
        for rule in (*ENTITY_TYPES, *extra_rules)
    }
    overall = compute_metrics(
        "micro",
        sum(tp_counts.values()),
        sum(fp_counts.values()),
        sum(fn_counts.values()),
    )
    return EvalReport(
        config=config,
        enabled_rules=list(enabled_rules) if enabled_rules is not None else list(ALL_RULES),
        dataset_size=len(samples),
        negative_samples=sum(1 for sample in samples if not sample.entities),
        gold_entities=sum(gold_counts.values()),
        overall=overall,
        per_type=per_type,
        results=results,
    )
