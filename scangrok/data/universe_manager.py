
"""Dynamic ticker-universe composition for ScanGrok."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

_SYMBOL_PATTERN = re.compile(r"^[A-Z][A-Z0-9]*(?:[.-][A-Z0-9]+)*$")


def normalize_symbol(value: str) -> str:
    """Normalize and validate a US equity ticker symbol."""

    if not isinstance(value, str):
        raise TypeError("Ticker symbols must be strings.")

    symbol = value.strip().upper()

    if not symbol or not _SYMBOL_PATTERN.fullmatch(symbol):
        raise ValueError(f"Invalid ticker symbol: {value!r}")

    return symbol


@dataclass(frozen=True)
class UniverseConfig:
    """Configuration controlling which ticker lists are combined."""

    active_lists: tuple[str, ...]
    custom_symbols: tuple[str, ...] = ()
    exclude_symbols: tuple[str, ...] = ()
    max_tickers: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.active_lists, tuple):
            raise TypeError("active_lists must be a tuple.")

        if not self.active_lists:
            raise ValueError("At least one active ticker list is required.")

        normalized_lists = tuple(
            name.strip().lower()
            for name in self.active_lists
            if isinstance(name, str) and name.strip()
        )

        if len(normalized_lists) != len(self.active_lists):
            raise ValueError("Every active list must have a valid name.")

        if len(set(normalized_lists)) != len(normalized_lists):
            raise ValueError("Duplicate active list names are not allowed.")

        if (
            isinstance(self.max_tickers, bool)
            or not isinstance(self.max_tickers, int)
            or self.max_tickers < 0
        ):
            raise ValueError("max_tickers must be a non-negative integer.")

        for symbol in self.custom_symbols:
            normalize_symbol(symbol)

        for symbol in self.exclude_symbols:
            normalize_symbol(symbol)

        object.__setattr__(self, "active_lists", normalized_lists)
        object.__setattr__(
            self,
            "custom_symbols",
            tuple(normalize_symbol(s) for s in self.custom_symbols),
        )
        object.__setattr__(
            self,
            "exclude_symbols",
            tuple(normalize_symbol(s) for s in self.exclude_symbols),
        )


@dataclass(frozen=True)
class UniverseListData:
    """Constituent symbols and provenance returned by one source."""

    symbols: Sequence[str]
    source: str
    retrieved_at: datetime | None = None


class UniverseSource(Protocol):
    """Interface implemented by live or offline constituent sources."""

    def fetch(self, list_name: str) -> UniverseListData:
        """Return the current constituents for a named list."""


@dataclass(frozen=True)
class UniverseSnapshot:
    """Auditable result of composing the configured ticker universe."""

    symbols: tuple[str, ...]
    memberships: dict[str, tuple[str, ...]]
    sources: dict[str, str]
    retrieved_at: dict[str, datetime]
    excluded_symbols: tuple[str, ...]
    duplicate_symbols: tuple[str, ...]
    invalid_symbols: dict[str, tuple[str, ...]]
    errors: dict[str, str]
    created_at: datetime
    total_before_limit: int


class UniverseManager:
    """Combine configured ticker lists into one normalized universe."""

    def __init__(
        self,
        config: UniverseConfig,
        sources: Mapping[str, UniverseSource],
    ) -> None:
        if not isinstance(config, UniverseConfig):
            raise TypeError("config must be a UniverseConfig.")

        if not isinstance(sources, Mapping):
            raise TypeError("sources must be a mapping.")

        self.config = config
        self.sources = {
            name.strip().lower(): source
            for name, source in sources.items()
        }

    def build(self) -> UniverseSnapshot:
        """Build a deduplicated snapshot from all active ticker lists."""

        created_at = datetime.now(UTC)
        memberships: dict[str, list[str]] = {}
        source_names: dict[str, str] = {}
        retrieved_at: dict[str, datetime] = {}
        excluded_found: set[str] = set()
        duplicates: set[str] = set()
        invalid_symbols: dict[str, tuple[str, ...]] = {}
        errors: dict[str, str] = {}

        excluded = set(self.config.exclude_symbols)

        # Shared providers can cache raw downloads during this build only.
        prepared_sources: set[int] = set()
        for source in self.sources.values():
            if id(source) not in prepared_sources:
                prepared_sources.add(id(source))
                begin_build = getattr(source, "begin_build", None)
                if callable(begin_build):
                    begin_build()

        for list_name in self.config.active_lists:
            if list_name == "custom":
                data = UniverseListData(
                    symbols=self.config.custom_symbols,
                    source="configuration",
                    retrieved_at=created_at,
                )
            else:
                source = self.sources.get(list_name)

                if source is None:
                    errors[list_name] = "No source configured for this list."
                    continue

                try:
                    data = source.fetch(list_name)
                except (ValueError, TypeError, RuntimeError, OSError) as exc:
                    errors[list_name] = (
                        f"{type(exc).__name__}: {exc}"
                    )
                    continue

            if not isinstance(data, UniverseListData):
                errors[list_name] = (
                    "Source must return a UniverseListData object."
                )
                continue

            if not isinstance(data.source, str) or not data.source.strip():
                errors[list_name] = "Source name is missing or invalid."
                continue

            if data.retrieved_at is not None and not isinstance(
                data.retrieved_at, datetime
            ):
                errors[list_name] = "Invalid source retrieval timestamp."
                continue

            list_timestamp = data.retrieved_at or created_at

            source_names[list_name] = data.source.strip()
            retrieved_at[list_name] = list_timestamp

            seen_in_list: set[str] = set()
            invalid_for_list: list[str] = []

            if isinstance(data.symbols, (str, bytes)) or not isinstance(
                data.symbols, Sequence
            ):
                errors[list_name] = "Source symbols must be a sequence."
                source_names.pop(list_name, None)
                retrieved_at.pop(list_name, None)
                continue

            for raw_symbol in data.symbols:
                try:
                    symbol = normalize_symbol(raw_symbol)
                except (TypeError, ValueError):
                    invalid_for_list.append(str(raw_symbol))
                    continue

                if symbol in seen_in_list:
                    duplicates.add(symbol)
                    continue

                seen_in_list.add(symbol)

                if symbol in excluded:
                    excluded_found.add(symbol)
                    continue

                if symbol in memberships:
                    duplicates.add(symbol)
                    memberships[symbol].append(list_name)
                else:
                    memberships[symbol] = [list_name]

            if invalid_for_list:
                invalid_symbols[list_name] = tuple(invalid_for_list)

        all_symbols = list(memberships)
        total_before_limit = len(all_symbols)

        if self.config.max_tickers:
            all_symbols = all_symbols[: self.config.max_tickers]

        final_symbols = tuple(all_symbols)
        final_memberships = {
            symbol: tuple(memberships[symbol])
            for symbol in final_symbols
        }

        return UniverseSnapshot(
            symbols=final_symbols,
            memberships=final_memberships,
            sources=source_names,
            retrieved_at=retrieved_at,
            excluded_symbols=tuple(sorted(excluded_found)),
            duplicate_symbols=tuple(sorted(duplicates)),
            invalid_symbols=invalid_symbols,
            errors=errors,
            created_at=created_at,
            total_before_limit=total_before_limit,
        )
