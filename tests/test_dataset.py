"""Tests for dataset format, validation, reproducibility and real-masker wiring."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from pii_bench.dataset import (
    ENTITY_TYPES,
    Entity,
    Sample,
    entity_value_error,
    is_valid_entity_value,
    load_dataset,
    validate_dataset_file,
    validate_samples,
)
from pii_bench.evaluate import REGEX_RULES, evaluate_samples

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data" / "dataset.jsonl"
GENERATOR_PATH = ROOT / "data" / "generate_dataset.py"


def _load_generator_module():
    spec = importlib.util.spec_from_file_location("pii_bench_generate_dataset", GENERATOR_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dataset_file_passes_validation() -> None:
    assert validate_dataset_file(DATASET_PATH) == []


def test_dataset_size_and_composition() -> None:
    samples = load_dataset(DATASET_PATH)
    assert 120 <= len(samples) <= 200
    assert [sample.id for sample in samples] == [
        f"s{index:03d}" for index in range(1, len(samples) + 1)
    ]

    negatives = [sample for sample in samples if not sample.entities]
    negative_ratio = len(negatives) / len(samples)
    assert 0.30 <= negative_ratio <= 0.40

    counts = {entity_type: 0 for entity_type in ENTITY_TYPES}
    for sample in samples:
        if sample.entities:
            assert 1 <= len(sample.entities) <= 5
        for entity in sample.entities:
            counts[entity.type] += 1
    assert all(count >= 10 for count in counts.values()), counts
    assert sum(counts.values()) >= 180


def test_dataset_jsonl_lines_are_valid_json_objects() -> None:
    lines = DATASET_PATH.read_text(encoding="utf-8").splitlines()
    assert lines
    for line in lines:
        payload = json.loads(line)
        assert set(payload) == {"id", "text", "entities"}
        assert isinstance(payload["id"], str) and payload["id"]
        assert isinstance(payload["text"], str) and payload["text"]
        assert isinstance(payload["entities"], list)
        for entity in payload["entities"]:
            assert set(entity) == {"type", "value"}
            assert entity["type"] in ENTITY_TYPES
            assert entity["value"] in payload["text"]


def test_dataset_values_match_format_rules() -> None:
    samples = load_dataset(DATASET_PATH)
    for sample in samples:
        for entity in sample.entities:
            assert is_valid_entity_value(entity.type, entity.value), (
                sample.id,
                entity,
                entity_value_error(entity.type, entity.value),
            )


def test_validation_detects_bad_samples() -> None:
    bad_id = "110101199003071234"  # wrong check digit
    bad_card = "6222021234567890"  # fails Luhn
    bad_plate = "京I12345"  # letter I is not allowed
    samples = [
        Sample(
            id="b1",
            text="手机 12345，身份证 110101199003071234，卡 6222021234567890，车牌 京I12345。",
            entities=(
                Entity("phone_cn", "12345"),
                Entity("id_card_cn", bad_id),
                Entity("bank_card", bad_card),
                Entity("license_plate", bad_plate),
            ),
        ),
        Sample(id="b1", text="重复编号", entities=(Entity("phone_cn", "13812345678"),)),
        Sample(id="b3", text="联系人张三", entities=(Entity("unknown_type", "张三"),)),
        Sample(
            id="b4",
            text="北京市海淀区",
            entities=(Entity("location", "北京"), Entity("location", "北京市")),
        ),
        Sample(id="b5", text="张三和李四", entities=(Entity("person_name", "王五"),)),
        Sample(
            id="b6",
            text="张三张三",
            entities=(Entity("person_name", "张三"), Entity("person_name", "张三")),
        ),
    ]
    errors = "\n".join(validate_samples(samples))

    assert "duplicate sample id" in errors
    assert "not a valid mainland mobile number" in errors
    assert "ID card check digit is invalid" in errors
    assert "fails the Luhn checksum" in errors
    assert "not a valid 7/8-character plate" in errors
    assert "unknown entity type" in errors
    assert "overlapping gold values" in errors
    assert "does not appear in text" in errors
    assert "duplicate gold value" in errors


def test_generator_is_deterministic_and_matches_committed_dataset() -> None:
    generator = _load_generator_module()
    first = generator.render_dataset()
    second = generator.render_dataset()
    assert first == second
    assert first == DATASET_PATH.read_text(encoding="utf-8")
    assert generator.render_dataset(seed=generator.SEED + 1) != first


def test_real_masker_regex_rules_integration() -> None:
    pytest.importorskip("pii_gateway.masker")
    from pii_gateway.masker import Masker

    samples = [
        Sample(
            id="r1",
            text="联系人电话13812345678，邮箱 zhang@example.com。",
            entities=(
                Entity("phone_cn", "13812345678"),
                Entity("email", "zhang@example.com"),
            ),
        ),
        Sample(
            id="r2",
            text="假身份证 110101199003071234 和假卡 6222021234567890 都不应被脱敏。",
            entities=(),
        ),
        Sample(id="r3", text="订单号20231215001已发货。", entities=()),
    ]
    masker = Masker(rules=list(REGEX_RULES))
    report = evaluate_samples(samples, masker, config="regex", enabled_rules=list(REGEX_RULES))

    assert report.overall.tp == 2
    assert report.overall.fp == 0
    assert report.overall.fn == 0
    assert report.overall.f1 == 1.0


def test_real_masker_all_rules_integration() -> None:
    pytest.importorskip("pii_gateway.masker")
    from pii_gateway.masker import Masker

    sample = Sample(
        id="n1",
        text="张三的电话是13812345678，请尽快联系。",
        entities=(
            Entity("person_name", "张三"),
            Entity("phone_cn", "13812345678"),
        ),
    )
    masker = Masker()
    report = evaluate_samples([sample], masker, config="all")

    assert report.overall.tp == 2
    assert report.overall.fp == 0
    assert report.overall.fn == 0
    assert report.per_type["person_name"].tp == 1
    assert report.per_type["phone_cn"].tp == 1
