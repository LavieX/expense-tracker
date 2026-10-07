"""Shared Playwright browser-channel selection for enrichment providers."""

from __future__ import annotations

import os
import shutil


def resolve_browser_channel(env_var: str) -> str | None:
    """Resolve the Playwright browser channel to launch with.

    Prefers real Chrome over Playwright's bundled Chromium: the bundled
    build has repeatedly proven more likely to get trapped in retailer
    anti-automation flows (Amazon's signin loop, Target's PerimeterX
    challenge), while real Chrome sails through using the same saved
    session. Falls back to the bundled build if Chrome isn't installed.

    Args:
        env_var: Name of the environment variable that overrides this
            (e.g. ``"AMAZON_BROWSER_CHANNEL"``). An explicit override --
            including an empty string, to force the bundled build --
            always wins.

    Returns:
        ``"chrome"``, an explicit override value, or ``None`` (bundled
        Chromium) if Chrome isn't found on this machine.
    """
    if env_var in os.environ:
        return os.environ[env_var] or None
    if shutil.which("google-chrome") or shutil.which("google-chrome-stable"):
        return "chrome"
    return None
