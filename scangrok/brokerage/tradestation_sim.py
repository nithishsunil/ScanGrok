"""Fail-closed, read-only TradeStation SIM account client.

The SIM host is fixed in code. This module deliberately has no LIVE host,
account fallback, or order-entry methods.
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import requests

SIM_API_BASE_URL = "https://sim-api.tradestation.com/v3"
TOKEN_URL = "https://signin.tradestation.com/oauth/token"
DEFAULT_TIMEOUT_SECONDS = 20


class TradeStationConfigurationError(ValueError):
    """Raised when SIM credentials or account configuration are missing."""


class TradeStationAPIError(RuntimeError):
    """Raised when TradeStation authentication or a read request fails."""


@dataclass(frozen=True)
class TradeStationSimCredentials:
    client_id: str
    client_secret: str
    refresh_token: str
    sim_account_id: str

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "TradeStationSimCredentials":
        source = os.environ if environ is None else environ
        names = {
            "client_id": "TS_CLIENT_ID",
            "client_secret": "TS_CLIENT_SECRET",
            "refresh_token": "TS_REFRESH_TOKEN",
            "sim_account_id": "TS_SIM_ACCOUNT_ID",
        }
        values = {field: source.get(name, "").strip() for field, name in names.items()}
        missing = [name for field, name in names.items() if not values[field]]
        if missing:
            raise TradeStationConfigurationError(
                "Missing required TradeStation SIM environment variables: "
                + ", ".join(missing)
            )
        return cls(**values)


class TradeStationSimClient:
    """TradeStation SIM API client limited to account and order reads."""

    def __init__(
        self,
        credentials: TradeStationSimCredentials,
        *,
        session: requests.Session | None = None,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        if not credentials.sim_account_id:
            raise TradeStationConfigurationError("TS_SIM_ACCOUNT_ID is required.")
        self.credentials = credentials
        self.session = session or requests.Session()
        self.timeout_seconds = timeout_seconds
        self._access_token: str | None = None

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        session: requests.Session | None = None,
    ) -> "TradeStationSimClient":
        return cls(TradeStationSimCredentials.from_env(environ), session=session)

    def _refresh_token(self) -> str:
        try:
            response = self.session.post(
                TOKEN_URL,
                data={
                    "grant_type": "refresh_token",
                    "client_id": self.credentials.client_id,
                    "client_secret": self.credentials.client_secret,
                    "refresh_token": self.credentials.refresh_token,
                },
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise TradeStationAPIError(
                "TradeStation SIM authentication failed; verify the configured "
                "GitHub secrets and API-key permissions."
            ) from exc
        token = payload.get("access_token") if isinstance(payload, Mapping) else None
        if not isinstance(token, str) or not token:
            raise TradeStationAPIError(
                "TradeStation authentication response did not contain an access token."
            )
        self._access_token = token
        return token

    def _get(self, path: str, *, params: Mapping[str, str] | None = None) -> dict[str, Any]:
        for attempt in range(2):
            token = self._access_token or self._refresh_token()
            try:
                response = self.session.get(
                    f"{SIM_API_BASE_URL}{path}",
                    params=params,
                    headers={"Authorization": f"Bearer {token}"},
                    timeout=self.timeout_seconds,
                )
                if response.status_code == 401 and attempt == 0:
                    self._access_token = None
                    continue
                response.raise_for_status()
                payload = response.json()
            except (requests.RequestException, ValueError) as exc:
                raise TradeStationAPIError(
                    "TradeStation SIM read request failed. Check API access and account permissions."
                ) from exc
            if not isinstance(payload, dict):
                raise TradeStationAPIError("TradeStation returned an unexpected response format.")
            return payload
        raise TradeStationAPIError("TradeStation SIM authentication was rejected.")

    def get_accounts(self) -> list[dict[str, Any]]:
        payload = self._get("/brokerage/accounts")
        accounts = payload.get("Accounts")
        if not isinstance(accounts, list):
            raise TradeStationAPIError("TradeStation accounts response was missing Accounts.")
        return [item for item in accounts if isinstance(item, dict)]

    def verify_sim_account(self) -> dict[str, Any]:
        """Confirm the configured account is visible to this SIM API key."""
        matches = [
            account for account in self.get_accounts()
            if str(account.get("AccountID", "")).strip() == self.credentials.sim_account_id
        ]
        if len(matches) != 1:
            raise TradeStationAPIError(
                "Configured TS_SIM_ACCOUNT_ID was not found exactly once in the TradeStation SIM account list."
            )
        return matches[0]

    def get_balances(self) -> dict[str, Any]:
        self.verify_sim_account()
        account_id = self.credentials.sim_account_id
        return self._get(f"/brokerage/accounts/{account_id}/balances")

    def get_positions(self) -> dict[str, Any]:
        self.verify_sim_account()
        account_id = self.credentials.sim_account_id
        return self._get(f"/brokerage/accounts/{account_id}/positions")

    def get_orders(self) -> dict[str, Any]:
        self.verify_sim_account()
        account_id = self.credentials.sim_account_id
        return self._get(f"/brokerage/accounts/{account_id}/orders")
