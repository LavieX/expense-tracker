"""Tests for download/base.py's Proton Pass credential lookup."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from expense_tracker.download.base import get_credentials


def _fake_item_json(username: str = "", email: str = "", password: str = "secret123") -> str:
    return json.dumps(
        {
            "item": {
                "content": {
                    "content": {
                        "Login": {
                            "username": username,
                            "email": email,
                            "password": password,
                        }
                    }
                }
            }
        }
    )


class TestGetCredentials:
    def test_uses_username_field_when_populated(self) -> None:
        proc = MagicMock(
            returncode=0,
            stdout=_fake_item_json(username="lavie", password="hunter2"),
            stderr="",
        )
        with patch("subprocess.run", return_value=proc) as mock_run:
            username, password = get_credentials(entry_title="Chase Bank")

        assert (username, password) == ("lavie", "hunter2")
        args = mock_run.call_args[0][0]
        assert args[:3] == ["pass-cli", "item", "view"]
        assert "--item-title" in args and "Chase Bank" in args
        assert "--vault-name" in args and "Financials" in args

    def test_falls_back_to_email_when_username_blank(self) -> None:
        proc = MagicMock(
            returncode=0,
            stdout=_fake_item_json(username="", email="lavie@example.com", password="hunter2"),
            stderr="",
        )
        with patch("subprocess.run", return_value=proc):
            username, password = get_credentials(entry_title="Venmo (Lavie)")

        assert username == "lavie@example.com"

    def test_respects_custom_vault_name(self) -> None:
        proc = MagicMock(returncode=0, stdout=_fake_item_json(username="x"), stderr="")
        with patch("subprocess.run", return_value=proc) as mock_run:
            get_credentials(entry_title="Amazon", vault_name="Personal")

        args = mock_run.call_args[0][0]
        assert "Personal" in args

    def test_pass_cli_not_installed_raises_runtime_error(self) -> None:
        with (
            patch("subprocess.run", side_effect=FileNotFoundError()),
            pytest.raises(RuntimeError, match="pass-cli is not installed"),
        ):
            get_credentials(entry_title="Chase Bank")

    def test_item_not_found_raises_value_error(self) -> None:
        proc = MagicMock(returncode=1, stdout="", stderr="Error: item not found")
        with (
            patch("subprocess.run", return_value=proc),
            pytest.raises(ValueError, match="not found"),
        ):
            get_credentials(entry_title="Nonexistent Item")

    def test_missing_password_raises_value_error(self) -> None:
        proc = MagicMock(
            returncode=0,
            stdout=_fake_item_json(username="lavie", password=""),
            stderr="",
        )
        with (
            patch("subprocess.run", return_value=proc),
            pytest.raises(ValueError, match="no username/email or password"),
        ):
            get_credentials(entry_title="Chase Bank")
