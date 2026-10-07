"""Tests for the shared Playwright browser-channel resolution helper."""

from __future__ import annotations

from unittest.mock import patch

from expense_tracker.enrichment.browser import resolve_browser_channel


def test_explicit_override_wins_over_chrome_detection():
    with (
        patch.dict("os.environ", {"FOO_BROWSER_CHANNEL": "firefox"}),
        patch("shutil.which", return_value="/usr/bin/google-chrome"),
    ):
        assert resolve_browser_channel("FOO_BROWSER_CHANNEL") == "firefox"


def test_empty_override_forces_bundled_build():
    with (
        patch.dict("os.environ", {"FOO_BROWSER_CHANNEL": ""}),
        patch("shutil.which", return_value="/usr/bin/google-chrome"),
    ):
        assert resolve_browser_channel("FOO_BROWSER_CHANNEL") is None


def test_defaults_to_chrome_when_installed():
    with patch.dict("os.environ", clear=False):
        import os

        os.environ.pop("FOO_BROWSER_CHANNEL", None)
        with patch("shutil.which", return_value="/usr/bin/google-chrome"):
            assert resolve_browser_channel("FOO_BROWSER_CHANNEL") == "chrome"


def test_falls_back_to_bundled_build_when_chrome_missing():
    with patch.dict("os.environ", clear=False):
        import os

        os.environ.pop("FOO_BROWSER_CHANNEL", None)
        with patch("shutil.which", return_value=None):
            assert resolve_browser_channel("FOO_BROWSER_CHANNEL") is None
