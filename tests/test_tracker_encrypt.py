"""Encrypted tracker copy: round trip, wrong password, and no plaintext leakage."""

from __future__ import annotations

import pytest
from cryptography.exceptions import InvalidTag

from src.tracker.encrypt import decrypt_page, encrypt_page

HTML = "<!doctype html><html><body><h1>secret-node-004</h1></body></html>"


def test_round_trip_and_no_plaintext():
    page = encrypt_page(HTML, "correct horse battery", iterations=1000)
    assert "secret-node-004" not in page
    assert decrypt_page(page, "correct horse battery") == HTML


def test_wrong_password_fails():
    page = encrypt_page(HTML, "correct horse battery", iterations=1000)
    with pytest.raises(InvalidTag):
        decrypt_page(page, "wrong password here!")


def test_short_password_rejected():
    with pytest.raises(ValueError):
        encrypt_page(HTML, "short")
