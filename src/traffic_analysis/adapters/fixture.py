"""Deterministic tracked detections for exercising the pipeline without inference."""

from hashlib import sha256
from pathlib import Path

from pydantic import BaseModel, ConfigDict, TypeAdapter

from traffic_analysis.contracts import (
    ModelIdentity,
    NonNegativeInt,
    RunKind,
    TrackedDetection,
    VehicleClass,
    VideoFrame,
)


class _FixtureFrame(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame_index: NonNegativeInt
    detections: list[TrackedDetection]


class FixtureTracker:
    kind = RunKind.FIXTURE

    def __init__(self, fixture_path: Path) -> None:
        fixture_bytes = fixture_path.read_bytes()
        frames = TypeAdapter(list[_FixtureFrame]).validate_json(fixture_bytes)
        self._tracks: dict[int, tuple[TrackedDetection, ...]] = {}
        for frame in frames:
            if frame.frame_index in self._tracks:
                raise ValueError(f"Duplicate fixture frame index: {frame.frame_index}")
            if len({d.track_id for d in frame.detections}) != len(frame.detections):
                raise ValueError(f"Duplicate track ID in fixture frame {frame.frame_index}")
            self._tracks[frame.frame_index] = tuple(frame.detections)

        self._identity = ModelIdentity(
            name="synthetic-fixture",
            artifact_sha256=sha256(fixture_bytes).hexdigest(),
            config={},
            class_mapping={vehicle.value: vehicle for vehicle in VehicleClass},
        )

    @property
    def identity(self) -> ModelIdentity:
        return self._identity.model_copy(deep=True)

    def reset(self) -> None:
        """Satisfy the tracker lifecycle. Fixtures only depend on frame index."""

    def predict(self, frame: VideoFrame) -> list[TrackedDetection]:
        detections = self._tracks.get(frame.index, ())
        height, width = frame.image.shape[:2]
        for detection in detections:
            detection.bbox.validate_bounds(width, height)
        return list(detections)

    def close(self) -> None:
        """Satisfy the tracker lifecycle. The fixture file is already closed."""
