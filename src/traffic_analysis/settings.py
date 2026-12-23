"""Settings shared by the local worker and API."""

from os import environ
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, field_validator

from traffic_analysis.contracts import LocalPath, NonBlank


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True, validate_by_name=True)

    database_url: NonBlank = Field(validation_alias="DATABASE_URL", repr=False)
    artifact_root: LocalPath = Field(validation_alias="ARTIFACT_ROOT")
    db_connect_timeout_seconds: PositiveInt = Field(default=5, validation_alias="DB_CONNECT_TIMEOUT_SECONDS")
    stale_after_seconds: PositiveInt = Field(default=30, validation_alias="STALE_AFTER_SECONDS")

    @field_validator("artifact_root")
    @classmethod
    def resolve_artifact_root(cls, path: Path) -> Path:
        return path.resolve()

    @classmethod
    def from_env(cls) -> Self:
        names = ("DATABASE_URL", "ARTIFACT_ROOT", "DB_CONNECT_TIMEOUT_SECONDS", "STALE_AFTER_SECONDS")
        return cls.model_validate({name: environ[name] for name in names if name in environ})
