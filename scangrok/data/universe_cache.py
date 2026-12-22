
"""Persistent JSON cache for composed ticker-universe snapshots."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scangrok.data.universe_manager import UniverseSnapshot


class UniverseCacheError(RuntimeError):
    """Raised when a universe cache cannot be read or validated."""


@dataclass(frozen=True)
class CachedUniverse:
    """A cached snapshot together with its age and freshness status."""

    snapshot: UniverseSnapshot
    cached_at: datetime
    age_seconds: float
    stale: bool


class UniverseCache:
    """Save and retrieve universe snapshots using an atomic JSON file."""

    CACHE_VERSION = 1
    FILE_NAME = "universe_snapshot.json"

    def __init__(
        self,
        directory: str | Path = "output/cache/universe",
        ttl_hours: float = 24,
    ) -> None:
        if (
            isinstance(ttl_hours, bool)
            or not isinstance(ttl_hours, (int, float))
            or ttl_hours <= 0
        ):
            raise ValueError("ttl_hours must be a positive number.")

        self.directory = Path(directory)
        self.ttl_seconds = float(ttl_hours) * 3600
        self.path = self.directory / self.FILE_NAME

    def save(
        self,
        snapshot: UniverseSnapshot,
        cached_at: datetime | None = None,
    ) -> datetime:
        """Atomically save a universe snapshot."""

        if not isinstance(snapshot, UniverseSnapshot):
            raise TypeError("snapshot must be a UniverseSnapshot.")

        timestamp = cached_at or datetime.now(UTC)
        self._validate_datetime(timestamp, "cached_at")

        payload = {
            "cache_version": self.CACHE_VERSION,
            "cached_at": timestamp.isoformat(),
            "snapshot": self._snapshot_to_dict(snapshot),
        }

        self.directory.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.directory,
                suffix=".tmp",
                prefix="universe_",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                json.dump(
                    payload,
                    temporary_file,
                    indent=2,
                    sort_keys=True,
                )
                temporary_file.write("\n")
                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            os.replace(temporary_path, self.path)
        except (OSError, TypeError, ValueError) as exc:
            raise UniverseCacheError(
                f"Could not save universe cache: {exc}"
            ) from exc
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink(missing_ok=True)

        return timestamp

    def load(self, now: datetime | None = None) -> CachedUniverse | None:
        """Load the cache whether fresh or stale.

        Returns None when no cache file exists. Raises UniverseCacheError
        when an existing cache is corrupt or incompatible.
        """

        if not self.path.exists():
            return None

        current_time = now or datetime.now(UTC)
        self._validate_datetime(current_time, "now")

        try:
            with self.path.open("r", encoding="utf-8") as cache_file:
                payload = json.load(cache_file)

            if not isinstance(payload, dict):
                raise TypeError("Cache root must be a JSON object.")

            if payload.get("cache_version") != self.CACHE_VERSION:
                raise ValueError("Unsupported universe cache version.")

            cached_at = self._parse_datetime(payload["cached_at"])
            snapshot = self._snapshot_from_dict(payload["snapshot"])

            age_seconds = max(
                0.0,
                (current_time - cached_at).total_seconds(),
            )

            return CachedUniverse(
                snapshot=snapshot,
                cached_at=cached_at,
                age_seconds=age_seconds,
                stale=age_seconds > self.ttl_seconds,
            )

        except (
            OSError,
            KeyError,
            TypeError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            raise UniverseCacheError(
                f"Could not read universe cache: {exc}"
            ) from exc

    def load_fresh(
        self,
        now: datetime | None = None,
    ) -> CachedUniverse | None:
        """Return the cached snapshot only when it is within its TTL."""

        cached = self.load(now=now)

        if cached is None or cached.stale:
            return None

        return cached

    def load_last_known_good(
        self,
        now: datetime | None = None,
    ) -> CachedUniverse | None:
        """Return the last saved snapshot, including when it is stale."""

        return self.load(now=now)

    @staticmethod
    def _validate_datetime(value: datetime, field_name: str) -> None:
        if not isinstance(value, datetime):
            raise TypeError(f"{field_name} must be a datetime.")

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"{field_name} must be timezone-aware.")

    @classmethod
    def _parse_datetime(cls, value: Any) -> datetime:
        if not isinstance(value, str):
            raise TypeError("Timestamp must be a string.")

        parsed = datetime.fromisoformat(value)
        cls._validate_datetime(parsed, "timestamp")
        return parsed.astimezone(UTC)

    @classmethod
    def _snapshot_to_dict(
        cls,
        snapshot: UniverseSnapshot,
    ) -> dict[str, Any]:
        cls._validate_datetime(snapshot.created_at, "created_at")

        for timestamp in snapshot.retrieved_at.values():
            cls._validate_datetime(timestamp, "retrieved_at")

        return {
            "symbols": list(snapshot.symbols),
            "memberships": {
                key: list(value)
                for key, value in snapshot.memberships.items()
            },
            "sources": snapshot.sources,
            "retrieved_at": {
                key: value.isoformat()
                for key, value in snapshot.retrieved_at.items()
            },
            "excluded_symbols": list(snapshot.excluded_symbols),
            "duplicate_symbols": list(snapshot.duplicate_symbols),
            "invalid_symbols": {
                key: list(value)
                for key, value in snapshot.invalid_symbols.items()
            },
            "errors": snapshot.errors,
            "created_at": snapshot.created_at.isoformat(),
            "total_before_limit": snapshot.total_before_limit,
        }

    @classmethod
    def _snapshot_from_dict(
        cls,
        data: Any,
    ) -> UniverseSnapshot:
        if not isinstance(data, dict):
            raise TypeError("Snapshot must be a JSON object.")

        retrieved_at_data = data["retrieved_at"]

        if not isinstance(retrieved_at_data, dict):
            raise TypeError("retrieved_at must be a JSON object.")

        return UniverseSnapshot(
            symbols=tuple(data["symbols"]),
            memberships={
                key: tuple(value)
                for key, value in data["memberships"].items()
            },
            sources=dict(data["sources"]),
            retrieved_at={
                key: cls._parse_datetime(value)
                for key, value in retrieved_at_data.items()
            },
            excluded_symbols=tuple(data["excluded_symbols"]),
            duplicate_symbols=tuple(data["duplicate_symbols"]),
            invalid_symbols={
                key: tuple(value)
                for key, value in data["invalid_symbols"].items()
            },
            errors=dict(data["errors"]),
            created_at=cls._parse_datetime(data["created_at"]),
            total_before_limit=data["total_before_limit"],
        )
