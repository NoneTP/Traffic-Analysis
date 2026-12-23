from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from os import name as os_name
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

from traffic_analysis.adapters.fixture import FixtureTracker
from traffic_analysis.contracts import (
    LineConfig,
    ModelIdentity,
    RunStats,
    TrackedDetection,
    VideoFrame,
    VolumeBucket,
    load_sources,
)
from traffic_analysis.settings import Settings


TRACKS_PATH = Path(__file__).parent / "fixtures" / "tracks.json"
EXPECTED_CLASSES = {"car", "truck", "motorcycle", "pickup_truck", "van", "bus"}
DETECTION = {
    "track_id": "car-1",
    "vehicle_class": "car",
    "confidence": 0.9,
    "bbox": {"x1": 4, "y1": 5, "x2": 14, "y2": 15},
}


@pytest.mark.parametrize(
    "changes",
    [
        {"bbox": {"x1": float("nan"), "y1": 5, "x2": 14, "y2": 15}},
        {"bbox": {"x1": 14, "y1": 5, "x2": 4, "y2": 15}},
        {"bbox": {"x1": "4", "y1": 5, "x2": 14, "y2": 15}},
        {"confidence": 1.1},
        {"confidence": True},
        {"track_id": ""},
    ],
)
def test_invalid_detection_is_rejected(changes):
    with pytest.raises(ValueError):
        TrackedDetection(**(DETECTION | changes))


def test_unknown_class_requires_an_explicit_none():
    detection = TrackedDetection(**(DETECTION | {"vehicle_class": None}))
    assert detection.vehicle_class is None
    with pytest.raises(ValueError):
        TrackedDetection(**(DETECTION | {"vehicle_class": "unknown"}))


def test_counting_line_requires_distinct_endpoints():
    point = {"x": 20, "y": 48}
    with pytest.raises(ValueError, match="distinct"):
        LineConfig(line_id="main", start=point, end=point)


@pytest.mark.parametrize(
    "index, video_ms, shape",
    [(-1, 0, (96, 120, 3)), (0, -1, (96, 120, 3)), (0, 0, (96, 120))],
)
def test_invalid_frame_is_rejected(index, video_ms, shape):
    with pytest.raises(ValueError):
        VideoFrame(index=index, video_ms=video_ms, image=np.zeros(shape, dtype=np.uint8))


def test_fixture_tracks_all_six_classes_repeatably():
    adapter = FixtureTracker(TRACKS_PATH)
    image = np.zeros((96, 120, 3), dtype=np.uint8)
    first = VideoFrame(index=0, video_ms=0, image=image)
    second = VideoFrame(index=1, video_ms=100, image=image)

    assert adapter.kind == "fixture"
    assert adapter.identity.artifact_sha256 == sha256(TRACKS_PATH.read_bytes()).hexdigest()
    initial = adapter.predict(first)
    following = adapter.predict(second)
    assert len(initial) == len(following) == 6
    assert {d.vehicle_class for d in initial} == EXPECTED_CLASSES
    assert [(d.track_id, d.vehicle_class) for d in initial] == [
        (d.track_id, d.vehicle_class) for d in following
    ]
    assert all(d.bbox.y2 < 48 for d in initial)
    assert all(d.bbox.y2 > 48 for d in following)
    assert adapter.predict(VideoFrame(index=2, video_ms=200, image=image)) == []

    adapter.reset()
    assert adapter.predict(first) == initial
    adapter.predict(first).clear()
    assert adapter.predict(first) == initial
    adapter.close()


def test_fixture_rejects_boxes_outside_the_frame():
    adapter = FixtureTracker(TRACKS_PATH)
    frame = VideoFrame(index=0, video_ms=0, image=np.zeros((10, 10, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="outside the frame"):
        adapter.predict(frame)


def test_fixture_rejects_duplicate_frame_indices(tmp_path):
    fixture = tmp_path / "duplicate.json"
    entry = {"frame_index": 0, "detections": []}
    fixture.write_text(json.dumps([entry, entry]), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate fixture frame index"):
        FixtureTracker(fixture)


@pytest.fixture
def run_stats_fields():
    totals = {name: 0 for name in EXPECTED_CLASSES}
    totals["bus"] = 1
    return {
        "run_id": uuid4(),
        "status": "running",
        "kind": "fixture",
        "duration_ms": 1000,
        "processed_through_ms": 200,
        "heartbeat_at": datetime.now(timezone.utc),
        "is_stale": False,
        "totals": totals,
        "total": 1,
        "volume": [],
    }


def test_run_stats_require_all_six_class_totals(run_stats_fields):
    assert RunStats(**run_stats_fields).totals == run_stats_fields["totals"]

    del run_stats_fields["totals"]["van"]
    with pytest.raises(ValueError, match="all six vehicle classes"):
        RunStats(**run_stats_fields)


def test_run_stats_schema_requires_the_six_class_keys():
    totals_schema = RunStats.model_json_schema()["properties"]["totals"]
    assert set(totals_schema["required"]) == EXPECTED_CLASSES


def test_run_stats_reject_progress_beyond_the_video(run_stats_fields):
    run_stats_fields["processed_through_ms"] = 1001
    with pytest.raises(ValueError, match="cannot exceed video duration"):
        RunStats(**run_stats_fields)


def test_run_stats_require_a_timezone_and_normalize_to_utc(run_stats_fields):
    camera_time = datetime(2026, 12, 23, 7, 30, tzinfo=timezone(timedelta(hours=7)))
    run_stats_fields["heartbeat_at"] = camera_time
    stats = RunStats(**run_stats_fields)
    assert stats.heartbeat_at.isoformat() == "2026-12-23T00:30:00+00:00"

    run_stats_fields["heartbeat_at"] = camera_time.replace(tzinfo=None)
    with pytest.raises(ValueError, match="timezone"):
        RunStats(**run_stats_fields)


def test_run_stats_reject_timestamps_outside_the_utc_range(run_stats_fields):
    run_stats_fields["heartbeat_at"] = "0001-01-01T00:00:00+05:00"
    with pytest.raises(ValueError, match="outside the supported UTC range"):
        RunStats(**run_stats_fields)


def test_model_identity_rejects_non_finite_numbers_in_json_config():
    data = {
        "name": "fixture",
        "artifact_sha256": "0" * 64,
        "config": {"thresholds": [0.5, float("nan")]},
        "class_mapping": {},
    }
    with pytest.raises(ValueError, match="finite numbers"):
        ModelIdentity.model_validate_json(json.dumps(data))


def test_fixture_identity_stays_stable_when_a_caller_edits_the_returned_copy():
    adapter = FixtureTracker(TRACKS_PATH)
    identity = adapter.identity
    identity.class_mapping.clear()
    identity.config["changed"] = True

    assert set(adapter.identity.class_mapping) == EXPECTED_CLASSES
    assert adapter.identity.config == {}


@pytest.mark.parametrize("observed_ms, partial", [(0, True), (5000, False), (60_000, True)])
def test_recorded_buckets_require_observed_coverage(observed_ms, partial):
    with pytest.raises(ValueError):
        VolumeBucket(start_ms=0, end_ms=60_000, observed_ms=observed_ms, count=1, partial=partial)


def test_recorded_buckets_allow_a_short_terminal_interval():
    bucket = VolumeBucket(start_ms=60_000, end_ms=65_000, observed_ms=5000, count=1, partial=True)
    assert bucket.partial


@pytest.mark.parametrize("duration", [5000, 120_000])
def test_complete_recorded_buckets_must_be_a_full_minute(duration):
    with pytest.raises(ValueError):
        VolumeBucket(start_ms=0, end_ms=duration, observed_ms=duration, count=1, partial=False)


@pytest.fixture
def source_fields():
    return {
        "source_id": "junction",
        "name": "Junction",
        "path": "../clips/junction.mp4",
        "provenance": "Local test clip",
        "timing_mode": "cfr",
        "line": {"line_id": "main", "start": {"x": 4, "y": 48}, "end": {"x": 116, "y": 48}},
    }


def test_load_sources_resolves_manifest_relative_paths(tmp_path, source_fields):
    manifest = tmp_path / "config" / "sources.json"
    manifest.parent.mkdir()
    absolute_clip = tmp_path / "other.mp4"
    other_source = source_fields | {"source_id": "other", "path": str(absolute_clip)}
    manifest.write_text(json.dumps({"sources": [source_fields, other_source]}), encoding="utf-8")

    sources = load_sources(manifest)

    assert sources["junction"].path == (tmp_path / "clips" / "junction.mp4").resolve()
    assert sources["other"].path == absolute_clip.resolve()
    assert sources["junction"].line.line_id == "main"
    assert sources["junction"].timing_mode == "cfr"


def test_load_sources_rejects_duplicate_ids(tmp_path, source_fields):
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps({"sources": [source_fields, source_fields]}), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate source ID: junction"):
        load_sources(manifest)


@pytest.mark.parametrize(
    "changes, field",
    [
        ({"timing_mode": "wall-clock"}, "timing_mode"),
        ({"frame_rate": 30}, "frame_rate"),
        ({"path": " "}, "path"),
        ({"path": "clips/bad\0file.mp4"}, "NUL"),
    ],
)
def test_load_sources_rejects_invalid_source_fields(tmp_path, source_fields, changes, field):
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps({"sources": [source_fields | changes]}), encoding="utf-8")

    with pytest.raises(ValueError, match=field):
        load_sources(manifest)


@pytest.mark.skipif(os_name != "nt", reason="Windows path syntax")
@pytest.mark.parametrize("path", ["D:record.mp4", r"\record.mp4"])
def test_load_sources_rejects_partially_anchored_windows_paths(tmp_path, source_fields, path):
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps({"sources": [source_fields | {"path": path}]}), encoding="utf-8")

    with pytest.raises(ValueError, match="absolute path or a plain relative path"):
        load_sources(manifest)


@pytest.fixture
def settings_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", "postgresql://traffic:example-password@localhost/traffic")
    monkeypatch.setenv("ARTIFACT_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.delenv("DB_CONNECT_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("STALE_AFTER_SECONDS", raising=False)


def test_settings_reads_environment_with_positive_timeout_defaults(settings_environment, tmp_path):
    settings = Settings.from_env()

    assert settings.database_url.endswith("@localhost/traffic")
    assert "example-password" not in repr(settings)
    assert settings.artifact_root == (tmp_path / "artifacts").resolve()
    assert settings.db_connect_timeout_seconds == 5
    assert settings.stale_after_seconds == 30


def test_settings_accepts_timeout_overrides(settings_environment, monkeypatch):
    monkeypatch.setenv("DB_CONNECT_TIMEOUT_SECONDS", "8")
    monkeypatch.setenv("STALE_AFTER_SECONDS", "45")

    settings = Settings.from_env()

    assert settings.db_connect_timeout_seconds == 8
    assert settings.stale_after_seconds == 45


def test_settings_rejects_missing_or_invalid_environment(settings_environment, monkeypatch):
    monkeypatch.delenv("DATABASE_URL")
    monkeypatch.setenv("ARTIFACT_ROOT", " ")
    monkeypatch.setenv("DB_CONNECT_TIMEOUT_SECONDS", "0")

    with pytest.raises(ValueError) as error:
        Settings.from_env()

    for field in ("DATABASE_URL", "ARTIFACT_ROOT", "DB_CONNECT_TIMEOUT_SECONDS"):
        assert field in str(error.value)
    assert "example-password" not in str(error.value)
