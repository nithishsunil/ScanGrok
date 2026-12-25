"""V16.19 research-only source lineage and population reconciliation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any


def _digest(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _session_audit(
    selected: Any,
    session_positions: Mapping[str, int],
    *,
    allowed_start: int,
    allowed_end: int,
    horizon: int,
) -> dict[str, Any]:
    if not isinstance(selected, list):
        selected = []
    valid = [item for item in selected if isinstance(item, str)]
    unique = len(set(valid)) == len(valid)
    mapped = [session_positions[item] for item in valid if item in session_positions]
    missing = [item for item in valid if item not in session_positions]
    chronological = mapped == sorted(mapped)
    in_window = all(allowed_start <= pos < allowed_end for pos in mapped)
    spacing_ok = all(
        right - left >= horizon for left, right in zip(mapped, mapped[1:])
    )
    return {
        "declared_sessions": len(selected),
        "valid_session_ids": len(valid),
        "unique_sessions": unique,
        "mapped_sessions": len(mapped),
        "missing_sessions": missing,
        "chronological": chronological,
        "within_expected_window": in_window,
        "minimum_horizon_spacing": spacing_ok,
        "sample_count_matches_sessions": None,
        "passed": (
            len(valid) == len(selected)
            and unique
            and not missing
            and chronological
            and in_window
            and spacing_ok
        ),
    }


def _add_count_check(audit: dict[str, Any], declared_samples: Any) -> None:
    matches = isinstance(declared_samples, int) and not isinstance(
        declared_samples, bool
    ) and declared_samples == audit["declared_sessions"]
    audit["sample_count_matches_sessions"] = bool(matches)
    audit["passed"] = bool(audit["passed"] and matches)


def _get(mapping: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    value: Any = mapping
    for key in keys:
        if not isinstance(value, Mapping) or key not in value:
            return default
        value = value[key]
    return value


def reconcile_evidence_lineage(
    walk_forward: Mapping[str, Any],
    selection_sensitivity: Mapping[str, Any],
    signal_stability: Mapping[str, Any],
    evidence_depth: Mapping[str, Any],
) -> dict[str, Any]:
    """Reconcile source versions, sample populations, sessions, and holdout boundaries."""
    expected = (
        ("walk-forward", walk_forward, "V16.14"),
        ("selection-sensitivity", selection_sensitivity, "V16.16"),
        ("signal-stability", signal_stability, "V16.17"),
        ("evidence-depth", evidence_depth, "V16.18"),
    )
    for label, report, version in expected:
        if report.get("version") != version:
            raise ValueError(f"{label} input must be {version}.")
        if report.get("research_only") is not True or report.get("orders_placed") is not False:
            raise ValueError(f"{label} input must be research-only and confirm orders_placed=false.")

    source_versions = evidence_depth.get("source_versions", {})
    version_links = {
        "walk_forward": source_versions.get("walk_forward") == "V16.14",
        "selection_sensitivity": source_versions.get("selection_sensitivity") == "V16.16",
        "signal_stability": source_versions.get("signal_stability") == "V16.17",
    }
    if not all(version_links.values()):
        mismatches = [name for name, matches in version_links.items() if not matches]
        raise ValueError(
            "evidence-depth source_versions must identify the expected upstream versions: "
            + ", ".join(mismatches)
            + "."
        )
    ticker_sets = [
        set(walk_forward.get("results", {})),
        set(selection_sensitivity.get("results", {})),
        set(signal_stability.get("results", {})),
        set(evidence_depth.get("results", {})),
    ]
    ticker_coverage_matches = all(items == ticker_sets[0] for items in ticker_sets[1:])
    tickers = sorted(set.union(*ticker_sets))
    results: dict[str, Any] = {}
    totals = {
        "windows_checked": 0,
        "session_checks_failed": 0,
        "sample_count_mismatches": 0,
        "v16_17_population_mismatches": 0,
        "source_mapping_mismatches": 0,
        "holdout_boundary_violations": 0,
    }

    for ticker in tickers:
        walk_ticker = _get(walk_forward, "results", ticker, default={})
        selection_ticker = _get(selection_sensitivity, "results", ticker, default={})
        stability_ticker = _get(signal_stability, "results", ticker, default={})
        depth_ticker = _get(evidence_depth, "results", ticker, default={})
        observations = walk_ticker.get("observations", [])
        if not isinstance(observations, list) or not observations:
            results[ticker] = {"status": "MISSING_WALK_FORWARD_HISTORY"}
            continue
        sessions = [row.get("session") for row in observations if isinstance(row, dict)]
        if len(sessions) != len(observations) or any(not isinstance(x, str) for x in sessions):
            raise ValueError(f"{ticker} observations contain invalid session identifiers.")
        if len(set(sessions)) != len(sessions):
            raise ValueError(f"{ticker} observations contain duplicate sessions.")
        if sessions != sorted(sessions):
            raise ValueError(f"{ticker} observations are not chronological.")
        positions = {session: index for index, session in enumerate(sessions)}
        boundary = int(len(sessions) * 0.80)
        ticker_windows: dict[str, Any] = {}
        selection_horizons = selection_ticker.get("horizons", {})
        stability_horizons = stability_ticker.get("horizons", {})
        depth_horizons = depth_ticker.get("horizons", {})
        horizon_sets_match = (
            set(selection_horizons) == set(stability_horizons)
            == set(depth_horizons)
        )

        for horizon_key, horizon_data in selection_horizons.items():
            horizon = int(horizon_key)
            stability_horizon = stability_horizons.get(str(horizon_key), {})
            depth_horizon = depth_horizons.get(str(horizon_key), {})
            window_results: dict[str, Any] = {}
            for window_name, source_window, stability_name, depth_name, start, end in (
                ("all_periods", horizon_data.get("all_periods", {}), "all_periods",
                 "all_periods", 0, len(sessions)),
                ("reserved_test", horizon_data.get("reserved_test", {}), "reserved_test",
                 "reserved_test", boundary, len(sessions)),
            ):
                totals["windows_checked"] += 1
                baseline = source_window.get("non_overlapping", {})
                sensitivity = source_window.get("selection_sensitivity", {})
                selected = baseline.get("selected_sessions", [])
                baseline_audit = _session_audit(
                    selected, positions, allowed_start=start, allowed_end=end, horizon=horizon
                )
                _add_count_check(baseline_audit, baseline.get("samples"))
                seed_audits = []
                for run_index, run in enumerate(sensitivity.get("runs", [])):
                    summary = run.get("non_overlapping", {})
                    audit = _session_audit(
                        summary.get("selected_sessions", []), positions,
                        allowed_start=start, allowed_end=end, horizon=horizon,
                    )
                    _add_count_check(audit, summary.get("samples"))
                    audit["run_index"] = run_index
                    audit["start_signal_session"] = run.get("start_signal_session")
                    start_session = audit["start_signal_session"]
                    start_position = positions.get(start_session)
                    start_in_window = (
                        start_position is not None and start <= start_position < end
                    )
                    audit["start_signal_in_expected_window"] = bool(start_in_window)
                    audit["passed"] = bool(audit["passed"] and start_in_window)
                    seed_audits.append(audit)

                v17_samples = _get(
                    stability_horizon, stability_name, "qualification", "baseline_samples"
                )
                v17_matches = v17_samples == baseline.get("samples")
                v18_window = depth_horizon.get(depth_name, {})
                v18_selected = v18_window.get("baseline_selected_sessions")
                v18_mapped = v18_window.get("baseline_sessions_matched_to_source")
                v18_pct = v18_window.get("baseline_session_match_pct")
                v18_counts_match = (
                    v18_selected == len(selected)
                    and v18_mapped == baseline_audit["mapped_sessions"]
                    and (
                        v18_pct is None
                        or (len(selected) > 0 and abs(v18_pct - (baseline_audit["mapped_sessions"] / len(selected) * 100)) < 1e-8)
                    )
                )
                holdout_ok = baseline_audit["within_expected_window"] and all(
                    item["within_expected_window"] for item in seed_audits
                )
                window_passed = (
                    baseline_audit["passed"]
                    and all(item["passed"] for item in seed_audits)
                    and v17_matches
                    and v18_counts_match
                    and holdout_ok
                )
                totals["session_checks_failed"] += int(
                    not baseline_audit["passed"] or any(not x["passed"] for x in seed_audits)
                )
                totals["sample_count_mismatches"] += int(
                    not baseline_audit["sample_count_matches_sessions"]
                    or any(not x["sample_count_matches_sessions"] for x in seed_audits)
                )
                totals["v16_17_population_mismatches"] += int(not v17_matches)
                totals["source_mapping_mismatches"] += int(not v18_counts_match)
                totals["holdout_boundary_violations"] += int(not holdout_ok)
                window_results[window_name] = {
                    "status": "PASS" if window_passed else "FAIL",
                    "horizon_sessions": horizon,
                    "expected_source_window": {
                        "start_index_inclusive": start,
                        "end_index_exclusive": end,
                        "first_session": sessions[start] if start < end else None,
                        "last_session": sessions[end - 1] if start < end else None,
                    },
                    "baseline": baseline_audit,
                    "seed_run_count": len(seed_audits),
                    "seed_runs": seed_audits,
                    "v16_17_baseline_samples": v17_samples,
                    "v16_16_baseline_samples": baseline.get("samples"),
                    "v16_17_population_matches": bool(v17_matches),
                    "v16_18_source_mapping_matches": bool(v18_counts_match),
                    "reserved_test_boundary_valid": bool(holdout_ok),
                }
            ticker_windows[str(horizon_key)] = window_results
        results[ticker] = {
            "horizon_coverage_matches": bool(horizon_sets_match),
            "history": {
                "decision_sessions": len(sessions),
                "first_session": sessions[0],
                "last_session": sessions[-1],
                "reserved_test_boundary_index": boundary,
                "reserved_test_first_session": sessions[boundary] if boundary < len(sessions) else None,
            },
            "horizons": ticker_windows,
        }

    failed = any(
        ticker.get("status") == "MISSING_WALK_FORWARD_HISTORY"
        or ticker.get("horizon_coverage_matches") is False
        or any(
            window.get("status") != "PASS"
            for horizon in ticker.get("horizons", {}).values()
            for window in horizon.values()
        )
        for ticker in results.values()
    )
    passed = (
        all(version_links.values())
        and ticker_coverage_matches
        and not failed
        and bool(results)
    )
    return {
        "version": "V16.19",
        "method": "source_fingerprint_and_selected_session_population_reconciliation",
        "research_only": True,
        "source_versions": {
            "walk_forward": "V16.14",
            "selection_sensitivity": "V16.16",
            "signal_stability": "V16.17",
            "evidence_depth": "V16.18",
        },
        "source_sha256": {
            "walk_forward": _digest(walk_forward),
            "selection_sensitivity": _digest(selection_sensitivity),
            "signal_stability": _digest(signal_stability),
            "evidence_depth": _digest(evidence_depth),
        },
        "source_version_links": version_links,
        "ticker_coverage_matches": bool(ticker_coverage_matches),
        "summary": {
            **totals,
            "status": "PASS" if passed else "RECONCILIATION_REQUIRED",
            "all_windows_passed": bool(passed),
        },
        "results": results,
        "interpretation_warnings": [
            "SHA-256 fingerprints identify the exact JSON payloads reconciled; they do not prove the upstream data provider's correctness.",
            "The reserved-test split is checked against the chronological 80/20 partition used by V16.16.",
            "Seed runs overlap by construction and are sensitivity diagnostics, not independent replications.",
            "A reconciliation PASS establishes population and lineage consistency only, not predictive edge or options profitability.",
            "No model or thresholds are fitted, no signal rules or AI final filter are changed, and no orders are placed.",
        ],
        "model_fitted": False,
        "thresholds_fitted": False,
        "signal_rules_changed": False,
        "ai_final_filter_used": False,
        "options_pnl_calculated": False,
        "orders_placed": False,
    }
