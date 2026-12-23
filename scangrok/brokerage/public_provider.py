"""Read-only Public.com brokerage API adapter.

This module intentionally exposes account, portfolio, and quote reads only.
No order-entry, replacement, or cancellation methods are implemented.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any, Self

import httpx

DEFAULT_BASE_URL = "https://api.public.com"
DEFAULT_TIMEOUT_SECONDS = 20.0
DEFAULT_TOKEN_VALIDITY_MINUTES = 60


class PublicApiError(RuntimeError):
    """Raised when Public.com authentication or a read request fails."""


class PublicApiClient:
    """Small read-only client for the Public.com individual trading API."""

    provider_name = "public"

    def __init__(
        self,
        secret_key: str,
        account_number: str | None = None,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        token_validity_minutes: int = DEFAULT_TOKEN_VALIDITY_MINUTES,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not isinstance(secret_key, str) or not secret_key.strip():
            raise ValueError("Public secret key must be a non-empty string.")
        if account_number is not None and (
            not isinstance(account_number, str) or not account_number.strip()
        ):
            raise ValueError("account_number must be a non-empty string when set.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero.")
        if (
            isinstance(token_validity_minutes, bool)
            or not isinstance(token_validity_minutes, int)
            or not 5 <= token_validity_minutes <= 1440
        ):
            raise ValueError("token_validity_minutes must be between 5 and 1440.")

        self._secret_key = secret_key.strip()
        self._configured_account = (
            account_number.strip() if account_number is not None else None
        )
        self._base_url = base_url.rstrip("/")
        self._token_validity_minutes = token_validity_minutes
        self._http = http_client or httpx.Client(timeout=timeout_seconds)
        self._owns_http = http_client is None
        self._access_token: str | None = None
        self._token_expires_at = 0.0
        self._selected_account_id: str | None = None

    def close(self) -> None:
        """Close the internally-created HTTP client."""
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _url(self, path: str) -> str:
        return f"{self._base_url}{path}"

    @staticmethod
    def _response_json(response: httpx.Response) -> dict[str, Any]:
        try:
            payload = response.json()
        except ValueError as exc:
            raise PublicApiError("Public API returned invalid JSON.") from exc
        if not isinstance(payload, dict):
            raise PublicApiError("Public API returned an unexpected response shape.")
        return payload

    def _create_access_token(self) -> str:
        try:
            response = self._http.post(
                self._url("/userapiauthservice/personal/access-tokens"),
                json={
                    "secret": self._secret_key,
                    "validityInMinutes": self._token_validity_minutes,
                },
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise PublicApiError(
                f"Public authentication failed (HTTP {exc.response.status_code})."
            ) from exc
        except httpx.HTTPError as exc:
            raise PublicApiError("Unable to reach the Public authentication API.") from exc

        payload = self._response_json(response)
        token = payload.get("accessToken")
        if not isinstance(token, str) or not token:
            raise PublicApiError("Public authentication response did not include accessToken.")

        self._access_token = token
        self._token_expires_at = (
            time.monotonic() + self._token_validity_minutes * 60 - 30
        )
        return token

    def _get_access_token(self) -> str:
        if self._access_token is None or time.monotonic() >= self._token_expires_at:
            return self._create_access_token()
        return self._access_token

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        for attempt in range(2):
            token = self._get_access_token()
            try:
                response = self._http.request(
                    method,
                    self._url(path),
                    json=json_body,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/json",
                    },
                )
                if response.status_code == 401 and attempt == 0:
                    self._access_token = None
                    continue
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise PublicApiError(
                    f"Public API request failed (HTTP {exc.response.status_code})."
                ) from exc
            except httpx.HTTPError as exc:
                raise PublicApiError("Unable to reach the Public API.") from exc
            return self._response_json(response)

        raise PublicApiError("Public API authorization failed after token refresh.")

    def get_accounts(self) -> list[dict[str, Any]]:
        """Return brokerage accounts available to the configured API key."""
        payload = self._request("GET", "/userapigateway/trading/account")
        accounts = payload.get("accounts")
        if not isinstance(accounts, list):
            raise PublicApiError("Public accounts response did not include an accounts list.")
        return [account for account in accounts if isinstance(account, dict)]

    def _account_id(self) -> str:
        if self._selected_account_id is not None:
            return self._selected_account_id

        accounts = self.get_accounts()
        if not accounts:
            raise PublicApiError("No Public brokerage accounts are available.")

        if self._configured_account is not None:
            matches = [
                account
                for account in accounts
                if str(account.get("accountId", "")) == self._configured_account
                or str(account.get("accountNumber", "")) == self._configured_account
            ]
            if len(matches) != 1:
                raise PublicApiError(
                    "PUBLIC_ACCOUNT_NUMBER did not uniquely match an accessible "
                    "Public account ID/account number."
                )
            selected = matches[0]
        elif len(accounts) == 1:
            selected = accounts[0]
        else:
            raise PublicApiError(
                "Multiple Public accounts are available; set PUBLIC_ACCOUNT_NUMBER "
                "to the desired account ID/number."
            )

        account_id = selected.get("accountId")
        if not isinstance(account_id, str) or not account_id:
            raise PublicApiError("Selected Public account did not include accountId.")
        self._selected_account_id = account_id
        return account_id

    def get_portfolio(self) -> dict[str, Any]:
        """Return read-only balances, buying power, positions, and open orders."""
        account_id = self._account_id()
        return self._request(
            "GET",
            f"/userapigateway/trading/{account_id}/portfolio/v2",
        )

    @staticmethod
    def _validate_option_instrument(symbol: str, instrument_type: str) -> tuple[str, str]:
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("Option underlying symbol must be a non-empty string.")
        normalized_symbol = symbol.strip().upper()
        normalized_type = instrument_type.strip().upper() if isinstance(instrument_type, str) else ""
        if normalized_type not in {"EQUITY", "INDEX"}:
            raise ValueError("instrument_type must be EQUITY or INDEX.")
        return normalized_symbol, normalized_type

    def get_option_expirations(
        self,
        symbol: str,
        *,
        instrument_type: str = "EQUITY",
    ) -> list[str]:
        """Return Public's available option expiration dates for an underlying."""
        normalized_symbol, normalized_type = self._validate_option_instrument(
            symbol, instrument_type
        )
        account_id = self._account_id()
        payload = self._request(
            "POST",
            f"/userapigateway/marketdata/{account_id}/option-expirations",
            json_body={
                "instrument": {"symbol": normalized_symbol, "type": normalized_type}
            },
        )
        expirations = payload.get("expirations")
        if not isinstance(expirations, list) or not all(
            isinstance(value, str) and value for value in expirations
        ):
            raise PublicApiError(
                "Public option expirations response did not include valid expiration dates."
            )
        return expirations

    def get_option_chain(
        self,
        symbol: str,
        expiration_date: str,
        *,
        instrument_type: str = "EQUITY",
    ) -> dict[str, Any]:
        """Return the raw Public option chain for one underlying and expiration."""
        normalized_symbol, normalized_type = self._validate_option_instrument(
            symbol, instrument_type
        )
        if not isinstance(expiration_date, str) or not expiration_date.strip():
            raise ValueError("expiration_date must be a non-empty YYYY-MM-DD string.")
        account_id = self._account_id()
        payload = self._request(
            "POST",
            f"/userapigateway/marketdata/{account_id}/option-chain",
            json_body={
                "instrument": {"symbol": normalized_symbol, "type": normalized_type},
                "expirationDate": expiration_date.strip(),
            },
        )
        if not isinstance(payload.get("calls"), list) or not isinstance(
            payload.get("puts"), list
        ):
            raise PublicApiError(
                "Public option chain response must include calls and puts lists."
            )
        return payload

    def get_quotes(self, symbols: Sequence[str]) -> list[dict[str, Any]]:
        """Return real-time equity quotes for the supplied ticker symbols."""
        if isinstance(symbols, (str, bytes)) or not isinstance(symbols, Sequence):
            raise TypeError("symbols must be a sequence of ticker strings.")

        normalized: list[str] = []
        seen: set[str] = set()
        for symbol in symbols:
            if not isinstance(symbol, str) or not symbol.strip():
                raise ValueError("Every quote symbol must be a non-empty string.")
            ticker = symbol.strip().upper()
            if ticker in seen:
                raise ValueError(f"Duplicate quote symbol after normalization: {ticker}")
            seen.add(ticker)
            normalized.append(ticker)

        if not normalized:
            return []

        account_id = self._account_id()
        payload = self._request(
            "POST",
            f"/userapigateway/marketdata/{account_id}/quotes",
            json_body={
                "instruments": [
                    {"symbol": ticker, "type": "EQUITY"} for ticker in normalized
                ]
            },
        )
        quotes = payload.get("quotes")
        if not isinstance(quotes, list):
            raise PublicApiError("Public quotes response did not include a quotes list.")
        return [quote for quote in quotes if isinstance(quote, Mapping)]
