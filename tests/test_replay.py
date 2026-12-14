import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from contracts import read_input, validate_request, write_report
from pipeline import Bundle, replay

ROOT = Path(__file__).resolve().parents[1]


def run(family, example, precision="fp32"):
    request, digest = read_input(ROOT / "examples" / example)
    return request, replay(request, Bundle(ROOT / "models", family, precision), digest)


@pytest.mark.parametrize("precision", ("fp32", "int8"))
def test_end_to_end_known_and_unfamiliar(precision):
    _, report = run("orbit", "orbit-known.json", precision)
    assert report["quality"]["rejected"] == 8
    assert [row["label"] for row in report["windows"]] == ["high_inclination"] * 4
    _, report = run("orbit", "orbit-unfamiliar.json", precision)
    assert report["status"] == "withheld"
    assert len(report["windows"]) == 4
    assert all(row["label"] is None and "outside_size_support" in row["reasons"] for row in report["windows"])


def test_replay_with_no_positions_or_delayed_initialization():
    bundle = Bundle(ROOT / "models", "orbit")
    request, digest = read_input(ROOT / "examples" / "orbit-known.json")
    for row in request["rows"][:40]:
        row["position_km"] = None
    report = replay(request, bundle, digest)
    assert report["windows"][0]["reasons"] == ["estimator_warmup"]
    assert report["windows"][0]["known_class_confidence"] is None
    for row in request["rows"]:
        row["position_km"] = None
    report = replay(request, bundle, digest)
    assert report["status"] == "withheld" and report["reasons"] == ["insufficient_positions"]


def test_input_rejects_bad_cadence_and_partial_positions():
    request, _ = read_input(ROOT / "examples" / "orbit-known.json")
    request["rows"][1]["time_s"] = 120.0
    with pytest.raises(ValueError, match="cadence"):
        validate_request(request, "orbit_observations")
    request["rows"][1]["time_s"] = 60.0
    request["rows"][1]["position_km"] = [None, 0.0, 2.0]
    with pytest.raises(ValueError, match="finite number"):
        validate_request(request, "orbit_observations")


def test_duplicate_json_fields_and_nonfinite_number_refused(tmp_path):
    path = tmp_path / "input.json"
    path.write_text('{"schema_version":1,"schema_version":2}')
    with pytest.raises(ValueError, match="Duplicate"):
        read_input(path)
    path.write_text('{"value":NaN}')
    with pytest.raises(ValueError, match="Invalid JSON number"):
        read_input(path)


def test_telemetry_prefix_matches_with_future_removed_and_missing_rows():
    bundle = Bundle(ROOT / "models", "telemetry")
    req, digest = read_input(ROOT / "examples" / "telemetry-smap.json")
    complete = replay(req, bundle, digest)
    req["rows"] = req["rows"][:128]
    partial = replay(req, bundle, digest)
    np.testing.assert_allclose(
        [item["score"] for item in complete["samples"][4:128]],
        [item["score"] for item in partial["samples"][4:]], rtol=1e-6, atol=1e-6,
    )
    assert [item["alert"] for item in complete["samples"][:128]] == [
        item["alert"] for item in partial["samples"]
    ]
    for sample in req["rows"][30:50]:
        sample["value"] = None
    gapped = replay(req, bundle, digest)
    assert all(x["quality"] == "missing_input" and not x["alert"] and x["score"] is None
               for x in gapped["samples"][30:50])
    assert gapped["samples"][50]["quality"] == "insufficient_history"


def test_report_publish_is_atomic_and_protects_existing_output(tmp_path):
    path = tmp_path / "output.json"

    def contender(i):
        try:
            write_report(path, {"id": i, "values": [i] * 1000})
        except FileExistsError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(contender, range(8))) == 1
    result = json.loads(path.read_text())
    assert result["values"] == [result["id"]] * 1000
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_report(path, {"id": 10})
    assert path.read_bytes() == before


def test_model_integrity_failure_before_inference(tmp_path):
    config = json.loads((ROOT / "models/manifest.json").read_text())
    (tmp_path / "manifest.json").write_text(json.dumps(config))
    content = (ROOT / "models/orbit-fp32.onnx").read_bytes()
    (tmp_path / "orbit-fp32.onnx").write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
    with pytest.raises(ValueError, match="integrity"):
        Bundle(tmp_path, "orbit")


def test_examples_conform_to_published_schemas():
    from jsonschema import Draft202012Validator

    request_schema = Draft202012Validator(json.loads((ROOT / "schemas/request-v1.json").read_text()))
    report_schema = Draft202012Validator(json.loads((ROOT / "schemas/report-v1.json").read_text()))
    for family, example in (("orbit", "orbit-known.json"), ("orbit", "orbit-unfamiliar.json"),
                            ("telemetry", "telemetry-smap.json")):
        request, output = run(family, example)
        request_schema.validate(request)
        report_schema.validate(output)
