"""Tests for persistent universe snapshot caching."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from scangrok.data.universe_cache import (
    UniverseCache,
    UniverseCacheError,
)
from scangrok.data.universe_manager import UniverseSnapshot


@pytest.fixture
def sample_snapshot() -> UniverseSnapshot:
    created_at = datetime(2026, 12, 21, 17, 0, tzinfo=UTC)

    return UniverseSnapshot(
        symbols=("AAPL", "MSFT", "NVDA"),
        memberships={
            "AAPL": ("sp500",),
            "MSFT": ("sp500",),
            "NVDA": ("sp500", "custom"),
        },
        sources={"sp500": "Financial Modeling Prep"},
        retrieved_at={"sp500": created_at},
        excluded_symbols=("TSLA",),
        duplicate_symbols=("NVDA",),
        invalid_symbols={"sp500": ("INVALID SYMBOL",)},
        errors={},
        created_at=created_at,
        total_before_limit=3,
    )


def test_cache_round_trip(tmp_path, sample_snapshot):
    cache = UniverseCache(tmp_path, ttl_hours=24)
    cached_at = datetime(2026, 12, 21, 17, 5, tzinfo=UTC)

    cache.save(sample_snapshot, cached_at=cached_at)
    loaded = cache.load(now=cached_at + timedelta(minutes=5))

    assert loaded is not None
    assert loaded.snapshot == sample_snapshot
    assert loaded.cached_at == cached_at
    assert loaded.age_seconds == 300
    assert loaded.stale is False


def test_fresh_cache_is_returned(tmp_path, sample_snapshot):
    cache = UniverseCache(tmp_path, ttl_hours=24)
    cached_at = datetime(2026, 12, 21, 17, 0, tzinfo=UTC)

    cache.save(sample_snapshot, cached_at=cached_at)

    loaded = cache.load_fresh(
        now=cached_at + timedelta(hours=23),
    )

    assert loaded is not None
    assert loaded.stale is False


def test_expired_cache_is_not_returned_as_fresh(
    tmp_path,
    sample_snapshot,
):
    cache = UniverseCache(tmp_path, ttl_hours=24)
    cached_at = datetime(2026, 12, 21, 17, 0, tzinfo=UTC)

    cache.save(sample_snapshot, cached_at=cached_at)

    loaded = cache.load_fresh(
        now=cached_at + timedelta(hours=25),
    )

    assert loaded is None


def test_stale_cache_remains_available_as_last_known_good(
    tmp_path,
    sample_snapshot,
):
    cache = UniverseCache(tmp_path, ttl_hours=24)
    cached_at = datetime(2026, 12, 21, 17, 0, tzinfo=UTC)

    cache.save(sample_snapshot, cached_at=cached_at)

    loaded = cache.load_last_known_good(
        now=cached_at + timedelta(hours=30),
    )

    assert loaded is not None
    assert loaded.snapshot == sample_snapshot
    assert loaded.stale is True
    assert loaded.age_seconds == 30 * 3600


def test_missing_cache_returns_none(tmp_path):
    cache = UniverseCache(tmp_path)

    assert cache.load() is None
    assert cache.load_fresh() is None
    assert cache.load_last_known_good() is None


def test_corrupt_cache_raises_error(tmp_path):
    cache = UniverseCache(tmp_path)
    cache.directory.mkdir(parents=True, exist_ok=True)
    cache.path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(UniverseCacheError):
        cache.load()


def test_unsupported_cache_version_raises_error(tmp_path):
    cache = UniverseCache(tmp_path)
    cache.directory.mkdir(parents=True, exist_ok=True)

    cache.path.write_text(
        json.dumps(
            {
                "cache_version": 999,
                "cached_at": datetime.now(UTC).isoformat(),
                "snapshot": {},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(UniverseCacheError):
        cache.load()


def test_naive_timestamp_is_rejected(tmp_path, sample_snapshot):
    cache = UniverseCache(tmp_path)
    naive_time = datetime(2026, 12, 21, 17, 0)

    with pytest.raises(ValueError):
        cache.save(sample_snapshot, cached_at=naive_time)


def test_invalid_ttl_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        UniverseCache(tmp_path, ttl_hours=0)

    with pytest.raises(ValueError):
        UniverseCache(tmp_path, ttl_hours=-1)
