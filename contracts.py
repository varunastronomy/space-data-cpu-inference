"""Strict input schemas and atomic reports for the offline CPU replay CLI."""

import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

SCHEMA_VERSION = 1
MAX_ROWS = 50000
MAX_BYTES = 32 * 1024 * 1024


def _fields(value, expected, where):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f"{where} requires fields {', '.join(expected)}")


def _finite(value, where):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{where} must be a finite number")
    return float(value)


def _tag(value, where):
    if not isinstance(value, str) or not value.strip() or len(value) > 128 or not value.isprintable():
        raise ValueError(f"{where} must be a printable identifier with 1–128 characters")


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate field {key}")
        result[key] = value
    return result


def _bad_constant(value):
    raise ValueError(f"Invalid JSON number {value}")


def read_input(path):
    with path.open("rb") as file:
        raw = file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Input exceeds the 32 MiB replay limit")
    value = json.loads(raw, object_pairs_hook=_unique_pairs, parse_constant=_bad_constant)
    return value, hashlib.sha256(raw).hexdigest()


def validate_request(value, kind):
    required = ["schema_version", "kind", "source_id", "rows"]
    if kind == "telemetry_replay":
        required.append("channel")
    _fields(value, required, "Request")
    version = value["schema_version"]
    if type(version) is not int or version != SCHEMA_VERSION or value["kind"] != kind:
        raise ValueError(f"Expected {kind} with schema_version 1")
    _tag(value["source_id"], "source_id")
    if "channel" in value:
        _tag(value["channel"], "channel")
    rows = value["rows"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_ROWS:
        raise ValueError(f"Provide between 1 and {MAX_ROWS} rows")
    if kind == "telemetry_replay":
        readings = []
        for index, row in enumerate(rows):
            _fields(row, ("sample", "value"), f"Row {index}")
            if type(row["sample"]) is not int or row["sample"] != index:
                raise ValueError("Replay sample indexes must begin at zero and increase by one")
            reading = row["value"]
            if reading is not None:
                reading = _finite(reading, f"Row {index} value")
                if abs(reading) > 1e12:
                    raise ValueError("Replay value exceeds the supported numerical range")
            readings.append(reading)
        return readings

    times, positions, sigma = [], [], []
    for index, row in enumerate(rows):
        _fields(row, ("time_s", "position_km", "sigma_km"), f"Row {index}")
        stamp = _finite(row["time_s"], f"Row {index} time_s")
        noise = _finite(row["sigma_km"], f"Row {index} sigma_km")
        if stamp < 0 or not 0 < noise <= 1000:
            raise ValueError("Orbit time must be nonnegative and sigma between zero and 1000 km")
        if times and abs(stamp - times[-1] - 60.0) > 1e-6:
            raise ValueError("Orbit rows must use 60-second cadence with explicit null positions for gaps")
        position = row["position_km"]
        if position is not None:
            if not isinstance(position, list) or len(position) != 3:
                raise ValueError("position_km must contain three coordinates or be null")
            position = [_finite(x, f"Row {index} position_km") for x in position]
            if not 1000 <= math.hypot(*position) <= 100000:
                raise ValueError("Orbit coordinates are outside the simulation domain")
        times.append(stamp)
        positions.append(position if position is not None else [None, None, None])
        sigma.append(noise)
    return times, positions, sigma


def write_report(path: Path, report):
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as staged:
        temporary = Path(staged.name)
        try:
            staged.write(encoded)
            staged.flush()
            path.hardlink_to(temporary)
        finally:
            temporary.unlink()
