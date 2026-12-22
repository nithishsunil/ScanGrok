
"""Tests for universe cache and refresh orchestration."""

from datetime import UTC, datetime, timedelta

import pytest

from scangrok.data.universe_cache import UniverseCache
from scangrok.data.universe_manager import (
    UniverseConfig,
    UniverseListData,
    UniverseManager,
)
from scangrok.data.universe_service import (
    UniverseRefreshError,
    UniverseService,
)


class FakeUniverseSource:
    def __init__(self, symbols=None, should_fail=False):
        self.symbols = ["AAPL", "MSFT"] if symbols is None else symbols
        self.should_fail = should_fail
        self.calls = 0

    def fetch(self, list_name):
        self.calls += 1

        if self.should_fail:
            raise RuntimeError("Simulated provider failure.")

        return UniverseListData(
            symbols=self.symbols,
            source="Fake provider",
            retrieved_at=datetime.now(UTC),
        )


@pytest.fixture
def source():
    return FakeUniverseSource()


@pytest.fixture
def manager(source):
    return UniverseManager(
        config=UniverseConfig(active_lists=("sp500",)),
        sources={"sp500": source},
    )


@pytest.fixture
def cache(tmp_path):
    return UniverseCache(tmp_path, ttl_hours=24)


def test_fresh_cache_skips_provider(manager, source, cache):
    snapshot = manager.build()
    cache.save(snapshot)

    service = UniverseService(manager, cache)

    result = service.get_snapshot()

    assert result.origin == "cache"
    assert result.stale is False
    assert result.snapshot == snapshot
    assert source.calls == 1


def test_missing_cache_refreshes_and_saves(manager, source, cache):
    service = UniverseService(manager, cache)

    result = service.get_snapshot()

    assert result.origin == "refresh"
    assert result.stale is False
    assert result.snapshot.symbols == ("AAPL", "MSFT")
    assert source.calls == 1
    assert cache.load_fresh() is not None


def test_expired_cache_refreshes(manager, source, cache):
    old_snapshot = manager.build()
    old_time = datetime.now(UTC) - timedelta(hours=30)
    cache.save(old_snapshot, cached_at=old_time)

    service = UniverseService(manager, cache)
    result = service.get_snapshot()

    assert result.origin == "refresh"
    assert result.stale is False
    assert source.calls == 2


def test_provider_failure_uses_stale_cache(cache):
    good_source = FakeUniverseSource()
    good_manager = UniverseManager(
        UniverseConfig(active_lists=("sp500",)),
        {"sp500": good_source},
    )
    old_snapshot = good_manager.build()

    cache.save(
        old_snapshot,
        cached_at=datetime.now(UTC) - timedelta(hours=30),
    )

    failing_source = FakeUniverseSource(should_fail=True)
    failing_manager = UniverseManager(
        UniverseConfig(active_lists=("sp500",)),
        {"sp500": failing_source},
    )

    service = UniverseService(failing_manager, cache)
    result = service.get_snapshot()

    assert result.origin == "stale_cache"
    assert result.stale is True
    assert result.snapshot == old_snapshot
    assert "sp500" in result.errors


def test_provider_failure_without_cache_raises(manager, source, cache):
    source.should_fail = True
    service = UniverseService(manager, cache)

    with pytest.raises(UniverseRefreshError):
        service.get_snapshot()


def test_empty_universe_is_not_cached(tmp_path):
    empty_source = FakeUniverseSource(symbols=[])
    empty_manager = UniverseManager(
        UniverseConfig(active_lists=("sp500",)),
        {"sp500": empty_source},
    )
    empty_cache = UniverseCache(tmp_path)

    service = UniverseService(empty_manager, empty_cache)

    with pytest.raises(UniverseRefreshError):
        service.get_snapshot()

    assert empty_cache.load() is None


def test_cache_can_be_disabled(manager, source):
    service = UniverseService(
        manager=manager,
        cache=None,
        cache_enabled=False,
    )

    result = service.get_snapshot()

    assert result.origin == "refresh"
    assert result.stale is False
    assert source.calls == 1
