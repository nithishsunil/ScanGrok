
"""Orchestrate universe cache reads and provider refreshes."""

from __future__ import annotations

from dataclasses import dataclass

from scangrok.data.universe_cache import (
    CachedUniverse,
    UniverseCache,
    UniverseCacheError,
)
from scangrok.data.universe_manager import (
    UniverseManager,
    UniverseSnapshot,
)


class UniverseRefreshError(RuntimeError):
    """Raised when refresh fails and no usable cached snapshot exists."""


@dataclass(frozen=True)
class UniverseServiceResult:
    """Snapshot plus its origin and freshness information."""

    snapshot: UniverseSnapshot
    origin: str
    stale: bool
    cache_age_seconds: float | None
    errors: dict[str, str]
    warnings: tuple[str, ...] = ()


class UniverseService:
    """Use a fresh cache or refresh providers with stale-cache fallback."""

    def __init__(
        self,
        manager: UniverseManager,
        cache: UniverseCache | None = None,
        cache_enabled: bool = True,
    ) -> None:
        if not isinstance(manager, UniverseManager):
            raise TypeError("manager must be a UniverseManager.")

        if cache is not None and not isinstance(cache, UniverseCache):
            raise TypeError("cache must be a UniverseCache or None.")

        if not isinstance(cache_enabled, bool):
            raise TypeError("cache_enabled must be boolean.")

        if cache_enabled and cache is None:
            raise ValueError("A cache is required when caching is enabled.")

        self.manager = manager
        self.cache = cache
        self.cache_enabled = cache_enabled

    def get_snapshot(self) -> UniverseServiceResult:
        """Return a fresh cached or refreshed universe snapshot."""

        cache_warnings: list[str] = []

        if self.cache_enabled and self.cache is not None:
            try:
                cached = self.cache.load_fresh()
            except UniverseCacheError as exc:
                cached = None
                cache_warnings.append(str(exc))

            if cached is not None:
                return self._from_cache(cached, origin="cache")

        refreshed = self.manager.build()

        if not refreshed.symbols or refreshed.errors:
            refresh_errors = dict(refreshed.errors)

            if not refreshed.symbols:
                refresh_errors.setdefault(
                    "universe",
                    "Refresh returned an empty ticker universe.",
                )

            if self.cache_enabled and self.cache is not None:
                try:
                    last_known_good = self.cache.load_last_known_good()
                except UniverseCacheError as exc:
                    last_known_good = None
                    cache_warnings.append(str(exc))

                if last_known_good is not None:
                    return UniverseServiceResult(
                        snapshot=last_known_good.snapshot,
                        origin="stale_cache",
                        stale=True,
                        cache_age_seconds=last_known_good.age_seconds,
                        errors=refresh_errors,
                        warnings=tuple(cache_warnings),
                    )

            details = "; ".join(
                f"{name}: {message}"
                for name, message in refresh_errors.items()
            )
            raise UniverseRefreshError(
                "Universe refresh failed and no last-known-good "
                f"snapshot is available. {details}"
            )

        if not self.cache_enabled or self.cache is None:
            return UniverseServiceResult(
                snapshot=refreshed,
                origin="refresh",
                stale=False,
                cache_age_seconds=None,
                errors={},
                warnings=tuple(cache_warnings),
            )

        try:
            self.cache.save(refreshed)
            return UniverseServiceResult(
                snapshot=refreshed,
                origin="refresh",
                stale=False,
                cache_age_seconds=0.0,
                errors={},
                warnings=tuple(cache_warnings),
            )
        except UniverseCacheError as exc:
            cache_warnings.append(
                f"Fresh universe was not cached: {exc}"
            )
            return UniverseServiceResult(
                snapshot=refreshed,
                origin="refresh_uncached",
                stale=False,
                cache_age_seconds=None,
                errors={},
                warnings=tuple(cache_warnings),
            )

    @staticmethod
    def _from_cache(
        cached: CachedUniverse,
        origin: str,
    ) -> UniverseServiceResult:
        return UniverseServiceResult(
            snapshot=cached.snapshot,
            origin=origin,
            stale=cached.stale,
            cache_age_seconds=cached.age_seconds,
            errors={},
        )
