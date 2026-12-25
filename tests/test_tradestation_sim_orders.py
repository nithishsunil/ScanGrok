from typing import Any
import pytest
import requests
from scangrok.brokerage.tradestation_sim import SIM_API_BASE_URL, TradeStationSimClient, TradeStationSimCredentials

class Response:
    def __init__(self, payload: Any, status: int = 200):
        self.payload, self.status_code = payload, status
    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")
    def json(self):
        return self.payload

class Session:
    def __init__(self, posts: list[Response]):
        self.post_responses = list(posts)
        self.post_calls, self.get_calls = [], []
    def post(self, url: str, **kwargs: Any):
        self.post_calls.append({"url": url, **kwargs})
        if "signin.tradestation.com" in url:
            return Response({"access_token": "sim-token"})
        return self.post_responses.pop(0)
    def get(self, url: str, **kwargs: Any):
        self.get_calls.append({"url": url, **kwargs})
        return Response({"Accounts": [{"AccountID": "SIM123"}]})

def make_client(session):
    creds = TradeStationSimCredentials("client", "secret", "refresh", "SIM123")
    return TradeStationSimClient(creds, session=session)

def test_preview_uses_confirmation_endpoint_without_submitting():
    session = Session([Response({"OrderConfirmId": "confirm-123"})])
    result = make_client(session).preview_order({"Symbol": "AAPL"}, order_confirm_id="confirm-123")
    assert result == {"OrderConfirmId": "confirm-123"}
    assert session.post_calls[-1]["url"] == f"{SIM_API_BASE_URL}/orderexecution/orderconfirm"
    assert session.post_calls[-1]["json"]["OrderConfirmID"] == "confirm-123"
    assert not any(c["url"].endswith("/orderexecution/orders") for c in session.post_calls)

def test_submit_uses_preview_id_and_sim_account():
    session = Session([Response({"Orders": [{"OrderID": "123"}]})])
    result = make_client(session).place_order({"Symbol": "AAPL"}, order_confirm_id="confirm-123")
    assert result["Orders"][0]["OrderID"] == "123"
    call = session.post_calls[-1]
    assert call["url"] == f"{SIM_API_BASE_URL}/orderexecution/orders"
    assert call["json"]["OrderConfirmID"] == "confirm-123"
    assert call["json"]["AccountID"] == "SIM123"

def test_submission_timeout_is_not_retried():
    class TimeoutSession(Session):
        def post(self, url: str, **kwargs: Any):
            if "signin.tradestation.com" in url:
                return Response({"access_token": "sim-token"})
            self.post_calls.append({"url": url, **kwargs})
            raise requests.Timeout("unknown broker state")
    session = TimeoutSession([])
    with pytest.raises(Exception, match="inspect SIM orders"):
        make_client(session).place_order({"Symbol": "AAPL"}, order_confirm_id="confirm-123")
    assert len(session.post_calls) == 1
