"""Dataset loading and validation for pii-bench."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ENTITY_TYPES: tuple[str, ...] = (
    "phone_cn",
    "email",
    "id_card_cn",
    "bank_card",
    "license_plate",
    "person_name",
    "organization",
    "location",
)

_PHONE_RE = re.compile(r"^1[3-9]\d{9}$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_ID_CARD_RE = re.compile(
    r"^[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx]$"
)
_BANK_CARD_RE = re.compile(r"^(?:62|4\d|5[1-5])\d{14,17}$")
_LICENSE_PLATE_RE = re.compile(
    r"^[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼]"
    r"[A-HJ-NP-Z][A-HJ-NP-Z0-9]{4,5}[A-HJ-NP-Z0-9挂学警港澳]$"
)

_ID_WEIGHTS = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
_ID_CHECK_CODES = "10X98765432"


class DatasetFormatError(ValueError):
    """Raised when a JSONL dataset file cannot be parsed into samples."""


@dataclass(frozen=True)
class Entity:
    """A gold PII entity: its rule type and the exact surface value."""

    type: str
    value: str


@dataclass(frozen=True)
class Sample:
    """One evaluation sample."""

    id: str
    text: str
    entities: tuple[Entity, ...]


def id_card_checksum_valid(value: str) -> bool:
    """Validate the GB 11643 check digit of an 18-character ID number."""
    if len(value) != 18:
        return False
    total = sum(int(char) * weight for char, weight in zip(value[:17], _ID_WEIGHTS))
    return _ID_CHECK_CODES[total % 11] == value[17].upper()


def luhn_valid(value: str) -> bool:
    """Validate a bank card number with the Luhn checksum."""
    if not value.isdigit():
        return False
    total = 0
    for index, char in enumerate(reversed(value)):
        digit = int(char)
        if index % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def entity_value_error(entity_type: str, value: str) -> str | None:
    """Return an error message if ``value`` is not valid for ``entity_type``."""
    if entity_type == "phone_cn":
        return None if _PHONE_RE.match(value) else "not a valid mainland mobile number"
    if entity_type == "email":
        return None if _EMAIL_RE.match(value) else "not a valid email address"
    if entity_type == "id_card_cn":
        if not _ID_CARD_RE.match(value):
            return "ID card does not match the 18-character format"
        if not id_card_checksum_valid(value):
            return "ID card check digit is invalid"
        return None
    if entity_type == "bank_card":
        if not _BANK_CARD_RE.match(value):
            return "bank card does not match the 16-19 digit format"
        if not luhn_valid(value):
            return "bank card fails the Luhn checksum"
        return None
    if entity_type == "license_plate":
        return None if _LICENSE_PLATE_RE.match(value) else "not a valid 7/8-character plate"
    if entity_type in ("person_name", "organization", "location"):
        return None if len(value) >= 2 else "NER entity value is too short"
    return f"unknown entity type: {entity_type}"


def is_valid_entity_value(entity_type: str, value: str) -> bool:
    """Return True when ``value`` satisfies the format rule for ``entity_type``."""
    return entity_value_error(entity_type, value) is None


def load_dataset(path: str | Path) -> list[Sample]:
    """Load and structurally parse a JSONL dataset file."""
    dataset_path = Path(path)
    samples: list[Sample] = []
    try:
        lines = dataset_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise DatasetFormatError(f"cannot read dataset {dataset_path}: {exc}") from exc

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            payload: Any = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetFormatError(f"line {line_number}: invalid JSON ({exc})") from exc
        if not isinstance(payload, dict):
            raise DatasetFormatError(f"line {line_number}: expected a JSON object")
        sample_id = payload.get("id")
        text = payload.get("text")
        raw_entities = payload.get("entities")
        if not isinstance(sample_id, str) or not sample_id:
            raise DatasetFormatError(f"line {line_number}: 'id' must be a non-empty string")
        if not isinstance(text, str) or not text:
            raise DatasetFormatError(f"line {line_number}: 'text' must be a non-empty string")
        if not isinstance(raw_entities, list):
            raise DatasetFormatError(f"line {line_number}: 'entities' must be a list")
        entities: list[Entity] = []
        for index, raw in enumerate(raw_entities):
            if not isinstance(raw, dict):
                raise DatasetFormatError(
                    f"line {line_number}: entities[{index}] must be an object"
                )
            entity_type = raw.get("type")
            value = raw.get("value")
            if not isinstance(entity_type, str) or not isinstance(value, str):
                raise DatasetFormatError(
                    f"line {line_number}: entities[{index}] needs string 'type' and 'value'"
                )
            entities.append(Entity(type=entity_type, value=value))
        samples.append(Sample(id=sample_id, text=text, entities=tuple(entities)))
    return samples


def validate_samples(samples: list[Sample]) -> list[str]:
    """Return a list of human-readable problems; an empty list means valid."""
    errors: list[str] = []
    seen_ids: set[str] = set()
    for sample in samples:
        prefix = f"{sample.id}:"
        if sample.id in seen_ids:
            errors.append(f"{prefix} duplicate sample id")
        seen_ids.add(sample.id)
        if not sample.text.strip():
            errors.append(f"{prefix} empty text")

        seen_values: set[str] = set()
        for entity in sample.entities:
            if entity.type not in ENTITY_TYPES:
                errors.append(f"{prefix} unknown entity type {entity.type!r}")
                continue
            if not entity.value:
                errors.append(f"{prefix} empty value for {entity.type}")
                continue
            if entity.value not in sample.text:
                errors.append(f"{prefix} value {entity.value!r} does not appear in text")
            problem = entity_value_error(entity.type, entity.value)
            if problem is not None:
                errors.append(f"{prefix} {entity.type} {entity.value!r}: {problem}")
            if entity.value in seen_values:
                errors.append(f"{prefix} duplicate gold value {entity.value!r}")
            seen_values.add(entity.value)

        values = [entity.value for entity in sample.entities]
        for i, first in enumerate(values):
            for second in values[i + 1 :]:
                if first != second and (first in second or second in first):
                    errors.append(
                        f"{prefix} overlapping gold values {first!r} and {second!r}"
                    )
    return errors


def validate_dataset_file(path: str | Path) -> list[str]:
    """Load ``path`` and return validation errors (parse errors included)."""
    try:
        samples = load_dataset(path)
    except DatasetFormatError as exc:
        return [str(exc)]
    return validate_samples(samples)
