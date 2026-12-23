"""Shared types for the video reader, tracker, counter, and statistics API."""

from datetime import datetime, timezone
from enum import Enum
from json import dumps
from pathlib import Path, PurePath
from typing import Annotated, Literal, Protocol, Self
from uuid import UUID

import numpy as np
from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
)
from pydantic import field_validator, model_validator


NonBlank = Annotated[str, StringConstraints(pattern=r"\S")]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-fA-F]{64}$")]
NonNegativeInt = Annotated[int, Field(strict=True, ge=0)]
PositiveInt = Annotated[int, Field(strict=True, gt=0)]
Coordinate = Annotated[float, Field(strict=True)]
NonNegativeFloat = Annotated[float, Field(strict=True, ge=0)]
PositiveFloat = Annotated[float, Field(strict=True, gt=0)]
Confidence = Annotated[float, Field(strict=True, ge=0, le=1)]
TimingMode = Literal["decoder", "cfr"]


def _to_utc(value: datetime) -> datetime:
    try:
        return value.astimezone(timezone.utc)
    except OverflowError as error:
        raise ValueError("Timestamp is outside the supported UTC range") from error


UtcDatetime = Annotated[AwareDatetime, AfterValidator(_to_utc)]


def _check_path(value: object) -> object:
    if not isinstance(value, (str, PurePath)):
        return value

    path_text = str(value)
    if not path_text.strip():
        raise ValueError("Path cannot be blank")
    if "\0" in path_text:
        raise ValueError("Path cannot contain a NUL character")

    path = Path(value)
    if path.anchor and not path.is_absolute():
        raise ValueError("Use an absolute path or a plain relative path")
    return value


LocalPath = Annotated[Path, BeforeValidator(_check_path)]


class VehicleClass(str, Enum):
    CAR = "car"
    TRUCK = "truck"
    MOTORCYCLE = "motorcycle"
    PICKUP_TRUCK = "pickup_truck"
    VAN = "van"
    BUS = "bus"


class RunKind(str, Enum):
    FIXTURE = "fixture"
    MODEL = "model"


class RunStatus(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Point(_Contract):
    x: Coordinate
    y: Coordinate


class BBox(_Contract):
    """Box edges in the original frame's pixel coordinates."""

    x1: Coordinate
    y1: Coordinate
    x2: Coordinate
    y2: Coordinate

    @model_validator(mode="after")
    def check_order(self) -> Self:
        if self.x1 >= self.x2 or self.y1 >= self.y2:
            raise ValueError("Bounding box must have positive width and height")
        return self

    def validate_bounds(self, width: int, height: int) -> None:
        if self.x1 < 0 or self.y1 < 0 or self.x2 > width or self.y2 > height:
            raise ValueError(f"Bounding box is outside the frame ({width} × {height})")


class LineConfig(_Contract):
    line_id: NonBlank
    start: Point
    end: Point
    tolerance_px: NonNegativeFloat = 3.0

    @model_validator(mode="after")
    def check_endpoints(self) -> Self:
        if self.start == self.end:
            raise ValueError("Counting line endpoints must be distinct")
        if min(self.start.x, self.start.y, self.end.x, self.end.y) < 0:
            raise ValueError("Counting line coordinates cannot be negative")
        return self


class VideoFrame(_Contract):
    """A decoded image in BGR channel order and its position in the video."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    index: NonNegativeInt
    video_ms: NonNegativeInt
    image: np.ndarray

    @field_validator("image")
    @classmethod
    def check_image_shape(cls, image: np.ndarray) -> np.ndarray:
        if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
            raise ValueError("Frame must be a nonempty image with three BGR channels")
        return image


class TrackedDetection(_Contract):
    track_id: NonBlank
    vehicle_class: VehicleClass | None
    bbox: BBox
    confidence: Confidence | None = None


class CrossingEvent(_Contract):
    track_id: NonBlank
    line_id: NonBlank
    vehicle_class: VehicleClass
    video_ms: NonNegativeInt
    frame_index: NonNegativeInt
    confidence: Confidence | None = None


class SourceConfig(_Contract):
    source_id: NonBlank
    name: NonBlank
    path: LocalPath
    line: LineConfig
    provenance: NonBlank
    timing_mode: TimingMode


class _SourceManifest(_Contract):
    sources: list[SourceConfig] = Field(min_length=1)


def load_sources(path: Path) -> dict[str, SourceConfig]:
    """Validate a JSON manifest and resolve recording paths beside it."""
    manifest_path = path.resolve()
    manifest = _SourceManifest.model_validate_json(manifest_path.read_bytes())
    sources: dict[str, SourceConfig] = {}
    for source in manifest.sources:
        if source.source_id in sources:
            raise ValueError(f"Duplicate source ID: {source.source_id}")
        source_path = (manifest_path.parent / source.path).resolve()
        sources[source.source_id] = source.model_copy(update={"path": source_path})
    return sources


class SourceMetadata(_Contract):
    content_sha256: Sha256
    width: PositiveInt
    height: PositiveInt
    fps: PositiveFloat
    duration_ms: PositiveInt
    frame_count: PositiveInt


class ModelIdentity(_Contract):
    name: NonBlank
    artifact_sha256: Sha256
    config: dict[str, JsonValue]
    class_mapping: dict[str, VehicleClass | None]

    @field_validator("config")
    @classmethod
    def check_json_numbers(cls, config: dict[str, JsonValue]) -> dict[str, JsonValue]:
        try:
            dumps(config, allow_nan=False)
        except ValueError as error:
            raise ValueError("Model configuration must contain only finite numbers") from error
        return config


class TrackerAdapter(Protocol):
    """The frame-to-track interface shared by fixtures and the real model."""

    @property
    def identity(self) -> ModelIdentity: ...

    @property
    def kind(self) -> RunKind: ...

    def reset(self) -> None: ...

    def predict(self, frame: VideoFrame) -> list[TrackedDetection]: ...

    def close(self) -> None: ...


class _RunProgress(_Contract):
    duration_ms: PositiveInt
    processed_through_ms: NonNegativeInt

    @model_validator(mode="after")
    def check_progress(self) -> Self:
        if self.processed_through_ms > self.duration_ms:
            raise ValueError("Processed time cannot exceed video duration")
        return self


class RunRecord(_RunProgress):
    run_id: UUID
    source_id: NonBlank
    kind: RunKind
    status: RunStatus
    started_at: UtcDatetime
    heartbeat_at: UtcDatetime
    finished_at: UtcDatetime | None = None
    error: str | None = None
    artifact_relative_path: str | None = None
    source_config: SourceConfig
    source_metadata: SourceMetadata
    model_identity: ModelIdentity
    software_version: NonBlank


class VolumeBucket(_Contract):
    start_ms: NonNegativeInt
    end_ms: PositiveInt
    observed_ms: PositiveInt
    count: NonNegativeInt
    partial: bool

    @model_validator(mode="after")
    def check_coverage(self) -> Self:
        minute_ms = 60_000
        duration = self.end_ms - self.start_ms
        if not 0 < duration <= minute_ms:
            raise ValueError("Minute bucket duration must be between 1 and 60,000 ms")
        if self.observed_ms > duration:
            raise ValueError("Observed time cannot exceed the bucket duration")
        if self.partial != (self.observed_ms < minute_ms):
            raise ValueError("A minute is partial when fewer than 60,000 ms were observed")
        return self


class RunStats(_RunProgress):
    run_id: UUID
    status: RunStatus
    kind: RunKind
    heartbeat_at: UtcDatetime
    is_stale: bool
    error: str | None = None
    totals: dict[VehicleClass, NonNegativeInt] = Field(
        json_schema_extra={"required": [vehicle.value for vehicle in VehicleClass]},
    )
    total: NonNegativeInt
    volume: list[VolumeBucket]
    artifact_url: str | None = None

    @model_validator(mode="after")
    def check_totals(self) -> Self:
        if set(self.totals) != set(VehicleClass):
            raise ValueError("Run totals must include all six vehicle classes")
        if self.total != sum(self.totals.values()):
            raise ValueError("Total must equal the sum of the class counts")
        return self
