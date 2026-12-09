"""Shared browser helpers for bank download and enrichment automation."""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

# Default auth state directory (relative to project root).
DEFAULT_AUTH_DIR = Path(".auth")

# Default Proton Pass vault holding bank/retailer login items.
DEFAULT_VAULT = "Financials"


def get_credentials(entry_title: str, vault_name: str = DEFAULT_VAULT) -> tuple[str, str]:
    """Read *username* and *password* for a login item from Proton Pass.

    Shells out to ``pass-cli`` (Proton Pass's CLI), which must already be
    logged in (``pass-cli login``). The login identifier is read from
    whichever of the item's "username" or "email" field is populated --
    Proton Pass login items commonly use one or the other, not both.

    Args:
        entry_title: Exact title of the Proton Pass item (e.g. "Chase Bank").
        vault_name: Vault the item lives in. Defaults to "Financials",
            which holds this project's bank, card, and Venmo logins.

    Raises:
        RuntimeError: If ``pass-cli`` isn't installed or isn't logged in.
        ValueError: If no matching item is found, or it has no
            username/email or password set.
    """
    try:
        result = subprocess.run(
            [
                "pass-cli",
                "item",
                "view",
                "--item-title",
                entry_title,
                "--vault-name",
                vault_name,
                "--output",
                "json",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except FileNotFoundError:
        raise RuntimeError(
            "pass-cli is not installed. Install Proton Pass's CLI and run 'pass-cli login' first."
        ) from None

    if result.returncode != 0:
        raise ValueError(
            f"Proton Pass entry {entry_title!r} not found in vault "
            f"{vault_name!r}: {result.stderr.strip()}"
        )

    data = json.loads(result.stdout)
    login = data["item"]["content"]["content"]["Login"]
    username = login.get("username") or login.get("email") or ""
    password = login.get("password") or ""
    if not username or not password:
        raise ValueError(
            f"Proton Pass entry {entry_title!r} has no username/email or password set."
        )

    logger.info("Credentials from Proton Pass (title: %s)", entry_title)
    return username, password


def profile_dir(bank: str, auth_dir: Path = DEFAULT_AUTH_DIR) -> Path:
    """Return (and create) the persistent browser profile directory for *bank*."""
    d = auth_dir / bank / "browser-profile"
    d.mkdir(parents=True, exist_ok=True)
    return d


def download_dir(bank: str, root: Path | None = None) -> Path:
    """Return (and create) the input directory for *bank*."""
    root = Path.cwd() if root is None else root
    d = root / "input" / bank
    d.mkdir(parents=True, exist_ok=True)
    return d


async def launch_persistent(
    playwright, bank: str, auth_dir: Path = DEFAULT_AUTH_DIR, headless: bool = False
):
    """Launch a Chromium browser with a persistent profile.

    The profile directory persists cookies, localStorage, and device
    fingerprints across sessions — so "Remember Me" actually works.

    Returns a ``BrowserContext`` (which also acts as the browser handle).
    """
    pdir = profile_dir(bank, auth_dir)

    context = await playwright.chromium.launch_persistent_context(
        user_data_dir=str(pdir),
        headless=headless,
        viewport={"width": 1280, "height": 900},
        accept_downloads=True,
        args=["--disable-blink-features=AutomationControlled", "--no-sandbox"],
    )
    return context


def launch_persistent_sync(
    playwright, bank: str, auth_dir: Path = DEFAULT_AUTH_DIR, headless: bool = False
):
    """Sync version of launch_persistent for enrichment scrapers."""
    pdir = profile_dir(bank, auth_dir)

    context = playwright.chromium.launch_persistent_context(
        user_data_dir=str(pdir),
        headless=headless,
        viewport={"width": 1280, "height": 900},
        accept_downloads=True,
        args=["--disable-blink-features=AutomationControlled", "--no-sandbox"],
    )
    return context
