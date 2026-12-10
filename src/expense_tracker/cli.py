"""Click CLI entry point for the expense command.

Handles argument parsing, config loading, and error display. All business
logic is delegated to ``pipeline``, ``categorizer``, ``config``, and
``export`` modules.
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

import click

from expense_tracker import __version__


def _validate_month(month: str) -> str:
    """Validate that *month* matches ``YYYY-MM`` and represents a real month.

    Returns the validated month string, or raises ``click.BadParameter``.
    """
    if not re.fullmatch(r"\d{4}-\d{2}", month):
        raise click.BadParameter(
            f"Invalid month format: {month!r}. Expected YYYY-MM (e.g. 2026-01)."
        )
    _, mon = month.split("-")
    mon_int = int(mon)
    if mon_int < 1 or mon_int > 12:
        raise click.BadParameter(f"Invalid month: {month!r}. Month must be between 01 and 12.")
    return month


def _configure_logging(verbose: bool, debug: bool) -> None:
    """Set up logging based on verbosity flags."""
    if debug:
        level = logging.DEBUG
    elif verbose:
        level = logging.INFO
    else:
        level = logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(levelname)s: %(message)s",
        force=True,
    )


@click.group()
@click.version_option(version=__version__, prog_name="expense-tracker")
def cli() -> None:
    """CLI tool for multi-account household expense tracking and categorization."""


@cli.command()
@click.option("--month", required=True, help="Target month in YYYY-MM format.")
@click.option("--no-llm", is_flag=True, default=False, help="Skip LLM categorization.")
@click.option("--verbose", is_flag=True, default=False, help="Detailed progress output.")
@click.option("--debug", is_flag=True, default=False, help="Developer-level diagnostics.")
def process(month: str, no_llm: bool, verbose: bool, debug: bool) -> None:
    """Run the full processing pipeline for a given month."""
    _configure_logging(verbose, debug)

    try:
        month = _validate_month(month)
    except click.BadParameter as exc:
        click.echo(f"Error: {exc.format_message()}", err=True)
        sys.exit(1)

    root = Path.cwd()

    # Load configuration
    try:
        from expense_tracker.config import (
            load_categories,
            load_config,
            load_exclude_patterns,
            load_rules,
        )

        config = load_config(root)
        categories = load_categories(root)
        rules = load_rules(root)
        exclude_patterns = load_exclude_patterns(root)
    except FileNotFoundError as exc:
        click.echo(
            f"Error: {exc}. Run 'expense init' to create the project structure.",
            err=True,
        )
        sys.exit(1)
    except Exception as exc:
        click.echo(f"Error loading configuration: {exc}", err=True)
        sys.exit(1)

    from expense_tracker.taxonomy import find_invalid_rules

    rule_problems = find_invalid_rules(rules, categories)

    # Select LLM adapter
    from expense_tracker.categorizer import categorize
    from expense_tracker.llm import AnthropicAdapter, ClaudeCodeAdapter, NullAdapter

    if no_llm or config.llm_provider == "none":
        llm_adapter = NullAdapter()
        if verbose:
            click.echo("LLM categorization disabled.")
    elif config.llm_provider == "anthropic":
        # Direct API (requires credits)
        llm_adapter = AnthropicAdapter(
            model=config.llm_model,
            api_key_env=config.llm_api_key_env,
        )
        if verbose:
            click.echo(f"Using LLM: Anthropic API ({config.llm_model})")
    else:
        # Default: Claude Code subprocess (uses Max subscription)
        llm_adapter = ClaudeCodeAdapter()
        if verbose:
            click.echo("Using LLM: Claude Code (Max subscription)")

    # Run the pipeline (stages 1-6: parse, filter, exclude, dedup, transfers, enrich,
    # rule-categorize, recurring)
    from expense_tracker.pipeline import run

    if verbose:
        click.echo(f"Processing month: {month}")

    try:
        pipeline_result = run(
            month=month,
            config=config,
            categories=categories,
            rules=rules,
            root=root,
            exclude_patterns=exclude_patterns,
        )
    except Exception as exc:
        click.echo(f"Error running pipeline: {exc}", err=True)
        sys.exit(1)

    pipeline_result.warnings.extend(
        f"Rule outside categories.toml taxonomy: {problem}" for problem in rule_problems
    )

    # Run LLM categorization on remaining uncategorized transactions
    try:
        cat_result = categorize(
            transactions=pipeline_result.transactions,
            rules=rules,
            categories=categories,
            llm_adapter=llm_adapter,
        )
        pipeline_result.transactions = cat_result.transactions
        pipeline_result.warnings.extend(cat_result.warnings)
        pipeline_result.errors.extend(cat_result.errors)
    except Exception as exc:
        click.echo(f"Warning: LLM categorization failed: {exc}", err=True)

    # Export results
    from expense_tracker.export import export, print_summary

    try:
        output_path = export(
            transactions=pipeline_result.transactions,
            output_dir=root / config.output_dir,
            month=month,
        )
        if verbose:
            click.echo(f"Wrote output to {output_path}")
    except Exception as exc:
        click.echo(f"Error writing output: {exc}", err=True)
        sys.exit(1)

    # Print summary
    print_summary(pipeline_result, month, categories=categories)


@cli.command()
@click.option(
    "--original", required=True, type=click.Path(exists=True), help="Original output CSV."
)
@click.option(
    "--corrected", required=True, type=click.Path(exists=True), help="User-corrected CSV."
)
@click.option("--verbose", is_flag=True, default=False, help="Show details of each learned rule.")
def learn(original: str, corrected: str, verbose: bool) -> None:
    """Compare original and corrected CSVs to learn new categorization rules."""
    _configure_logging(verbose, debug=False)
    root = Path.cwd()

    # Load rules
    try:
        from expense_tracker.config import load_categories, load_rules, save_learned_rules

        rules = load_rules(root)
        categories = load_categories(root)
    except FileNotFoundError as exc:
        click.echo(
            f"Error: {exc}. Run 'expense init' to create the project structure.",
            err=True,
        )
        sys.exit(1)
    except Exception as exc:
        click.echo(f"Error loading rules: {exc}", err=True)
        sys.exit(1)

    # Run the learn workflow
    from expense_tracker.categorizer import learn as categorizer_learn

    try:
        result = categorizer_learn(
            original_path=Path(original),
            corrected_path=Path(corrected),
            rules=rules,
            categories=categories,
        )
    except FileNotFoundError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)
    except KeyError as exc:
        click.echo(
            f"Error: CSV file is missing required column: {exc}",
            err=True,
        )
        sys.exit(1)
    except Exception as exc:
        click.echo(f"Error during learning: {exc}", err=True)
        sys.exit(1)

    # Save the updated learned rules
    try:
        save_learned_rules(root, result.rules)
    except Exception as exc:
        click.echo(f"Error saving learned rules: {exc}", err=True)
        sys.exit(1)

    # Print summary
    click.echo()
    click.echo("== Learn Summary ==")
    click.echo(f"  New rules added:    {result.added}")
    click.echo(f"  Rules updated:      {result.updated}")
    click.echo(f"  Conflicts skipped:  {result.skipped}")
    if result.invalid:
        click.echo(f"  Rejected (not in categories.toml): {len(result.invalid)}")
        for problem in result.invalid:
            click.echo(f"    {problem}")

    if verbose and (result.added > 0 or result.updated > 0):
        click.echo()
        learned = [r for r in result.rules if r.source == "learned"]
        click.echo("Learned rules:")
        for rule in learned:
            value = f"{rule.category}:{rule.subcategory}" if rule.subcategory else rule.category
            click.echo(f'  "{rule.pattern}" -> {value}')

    click.echo()


@cli.command()
@click.option(
    "--month",
    default=None,
    help="Legacy: enrich a month of local bank CSVs (YYYY-MM). Without it, enrich the "
    "Budget app's transactions to date.",
)
@click.option(
    "--source",
    default="all",
    show_default=True,
    type=click.Choice(["all", "amazon", "target", "venmo"], case_sensitive=False),
    help="Enrichment source to scrape.",
)
@click.option(
    "--since",
    default=None,
    help="App mode: earliest date to consider (YYYY-MM-DD). Default: 60 days ago; only "
    "months that still have un-itemized rows are scraped.",
)
@click.option(
    "--url",
    default="http://budget.lab",
    show_default=True,
    envvar="BUDGET_URL",
    help="App mode: Budget app base URL (needs BUDGET_API_TOKEN).",
)
@click.option("--headless", is_flag=True, default=False, help="Run browser in headless mode.")
@click.option(
    "--amazon-account",
    "amazon_account_labels",
    multiple=True,
    help="Restrict Amazon enrichment to these account labels (repeatable). "
    "Default: all configured [[enrichment.amazon]] accounts.",
)
@click.option(
    "--venmo-account",
    "venmo_account_labels",
    multiple=True,
    help="Restrict Venmo enrichment to these account labels, e.g. colleen/lavie "
    "(repeatable). Default: all accounts.",
)
@click.option("--verbose", is_flag=True, default=False, help="Detailed progress output.")
@click.option("--debug", is_flag=True, default=False, help="Developer-level diagnostics.")
def enrich(
    month: str | None,
    source: str,
    since: str | None,
    url: str,
    headless: bool,
    amazon_account_labels: tuple[str, ...],
    venmo_account_labels: tuple[str, ...],
    verbose: bool,
    debug: bool,
) -> None:
    """Scrape retailer order history and split bank transactions into items.

    By default this enriches the Budget app's own transactions (from bank
    feeds and uploads) up to today and sends the item lines to the app; run
    it whenever you like. ``--month`` keeps the old local-CSV behaviour for
    ``expense process``.
    """
    _configure_logging(verbose, debug)

    if month is not None:
        try:
            month = _validate_month(month)
        except click.BadParameter as exc:
            click.echo(f"Error: {exc.format_message()}", err=True)
            sys.exit(1)
        if source.lower() == "all":
            click.echo("Error: --month needs a single --source", err=True)
            sys.exit(1)

    root = Path.cwd()

    # Load configuration
    try:
        from expense_tracker.config import load_config

        config = load_config(root)
    except FileNotFoundError as exc:
        click.echo(
            f"Error: {exc}. Run 'expense init' to create the project structure.",
            err=True,
        )
        sys.exit(1)
    except Exception as exc:
        click.echo(f"Error loading configuration: {exc}", err=True)
        sys.exit(1)

    if month is None:
        _enrich_app(
            source,
            since,
            url,
            root,
            config,
            headless,
            amazon_account_labels,
            venmo_account_labels,
            verbose,
        )
        return

    # Build transaction list from pipeline parse stage for matching
    from expense_tracker.pipeline import run as pipeline_run

    try:
        from expense_tracker.config import (
            load_categories,
            load_exclude_patterns,
            load_rules,
        )

        categories = load_categories(root)
        rules = load_rules(root)
        exclude_patterns = load_exclude_patterns(root)
        pipeline_result = pipeline_run(
            month=month,
            config=config,
            categories=categories,
            rules=rules,
            root=root,
            exclude_patterns=exclude_patterns,
            enrich=False,
        )
        # Convert Transaction objects to dicts for the enrichment provider
        txn_dicts = [
            {
                "transaction_id": t.transaction_id,
                "date": t.date.isoformat(),
                "amount": str(t.amount),
                "merchant": t.merchant,
            }
            for t in pipeline_result.transactions
            if not t.is_transfer
        ]
    except Exception as exc:
        click.echo(f"Error loading transactions: {exc}", err=True)
        sys.exit(1)

    if verbose:
        click.echo(f"Found {len(txn_dicts)} non-transfer transactions for {month}")

    _run_enrich_source(
        source,
        month,
        txn_dicts,
        root,
        config,
        headless,
        amazon_account_labels,
        venmo_account_labels,
        verbose,
    )


API_TOKEN_FILE = Path.home() / ".config" / "expense-tracker" / "api-token"


def _api_token() -> str:
    """Budget app API token: ``BUDGET_API_TOKEN``, else ``~/.config/expense-tracker/api-token``."""
    import os

    token = os.environ.get("BUDGET_API_TOKEN", "").strip()
    if not token and API_TOKEN_FILE.is_file():
        token = API_TOKEN_FILE.read_text(encoding="utf-8").strip()
    if not token:
        click.echo(
            f"Error: set BUDGET_API_TOKEN or put the token in {API_TOKEN_FILE} "
            "(it's BUDGET_API_TOKEN in /opt/budget/.env on the server)",
            err=True,
        )
        sys.exit(1)
    return token


def _enrich_app(
    source: str,
    since: str | None,
    url: str,
    root: Path,
    config,
    headless: bool,
    amazon_account_labels: tuple[str, ...],
    venmo_account_labels: tuple[str, ...],
    verbose: bool,
) -> None:
    """Enrich the Budget app's transactions to date (see ``enrich_app``)."""
    import getpass
    from datetime import date as date_cls
    from datetime import timedelta

    import httpx

    from expense_tracker import enrich_app

    token = _api_token()
    try:
        start = date_cls.fromisoformat(since) if since else date_cls.today() - timedelta(days=60)
    except ValueError:
        click.echo("Error: --since must be YYYY-MM-DD", err=True)
        sys.exit(1)
    headers = {"Authorization": f"Bearer {token}", "X-Budget-User": getpass.getuser()}
    base = url.rstrip("/")
    try:
        resp = httpx.get(
            f"{base}/api/enrich/candidates",
            params={"since": start.isoformat()},
            headers=headers,
            timeout=60,
        )
    except httpx.HTTPError as exc:
        click.echo(f"Error: could not reach {base}: {exc}", err=True)
        sys.exit(1)
    if resp.status_code != 200:
        click.echo(f"Error: {resp.status_code} {resp.text[:200]}", err=True)
        sys.exit(1)
    cands = resp.json()["candidates"]

    sources = ["amazon", "target", "venmo"] if source.lower() == "all" else [source.lower()]
    for name in sources:
        retailer = name.title()
        months = enrich_app.months_to_scrape(cands, retailer)
        if not months:
            click.echo(f"{retailer}: nothing new to itemize since {start.isoformat()}")
            continue
        for month in months:
            click.echo(f"{retailer}: scraping {month} ...")
            try:
                _run_enrich_source(
                    name,
                    month,
                    enrich_app.provider_transactions(cands, month),
                    root,
                    config,
                    headless,
                    amazon_account_labels,
                    venmo_account_labels,
                    verbose,
                )
            except SystemExit:
                click.echo(f"{retailer} {month}: failed; continuing", err=True)

    groups, warnings = enrich_app.collect_groups(cands, root / config.enrichment_cache_dir)
    for warning in warnings:
        click.echo(f"Warning: {warning}", err=True)
    if not groups:
        click.echo("No new item detail to send to the app.")
        return
    resp = httpx.post(f"{base}/api/enrich", json={"groups": groups}, headers=headers, timeout=120)
    if resp.status_code != 200:
        click.echo(f"Error: {resp.status_code} {resp.text[:200]}", err=True)
        sys.exit(1)
    out = resp.json()
    click.echo(
        f"Sent to app: {out['split']} transactions split into {out['items']} items "
        f"({out['categorized']} categorized by rules"
        + ("; AI is categorizing the rest" if out.get("llm_started") else "")
        + f"); {out['skipped']} skipped"
    )
    for warning in out.get("warnings", []):
        click.echo(f"Warning: {warning}", err=True)


def _run_enrich_source(
    source: str,
    month: str,
    txn_dicts: list[dict],
    root: Path,
    config,
    headless: bool,
    amazon_account_labels: tuple[str, ...],
    venmo_account_labels: tuple[str, ...],
    verbose: bool,
) -> None:
    """Scrape one retailer for *month* and write cache files for *txn_dicts*.

    Exits with status 1 on errors (callers that loop catch ``SystemExit``).
    """
    cache_dir = root / config.enrichment_cache_dir
    source_lower = source.lower()

    if source_lower == "target":
        from expense_tracker.enrichment.target import enrich_target

        try:
            result = enrich_target(
                month=month,
                transactions=txn_dicts,
                cache_dir=cache_dir,
                headless=headless,
            )
        except ImportError as exc:
            click.echo(f"Error: {exc}", err=True)
            sys.exit(1)
        except Exception as exc:
            click.echo(f"Error during Target enrichment: {exc}", err=True)
            sys.exit(1)

    elif source_lower == "amazon":
        from expense_tracker.enrichment.amazon import AmazonEnrichmentProvider
        from expense_tracker.models import AmazonAccountConfig

        provider = AmazonEnrichmentProvider()

        # Convert ISO date strings back to date objects and amounts to Decimal
        # for the matching algorithm.
        from datetime import date as date_cls
        from decimal import Decimal as Dec

        normalized_txns = []
        for txn in txn_dicts:
            d = txn["date"]
            if isinstance(d, str):
                d = date_cls.fromisoformat(d)
            a = txn["amount"]
            if isinstance(a, str):
                a = Dec(a)
            normalized_txns.append(
                {
                    **txn,
                    "date": d,
                    "amount": a,
                }
            )

        # Determine Amazon accounts from config.
        # If no [[enrichment.amazon]] sections exist, fall back to a single
        # default account for backward compatibility.
        amazon_accounts = config.amazon_accounts
        if not amazon_accounts:
            amazon_accounts = [AmazonAccountConfig(label="default")]

        if amazon_account_labels:
            wanted = {label.lower() for label in amazon_account_labels}
            available = {a.label.lower() for a in amazon_accounts}
            missing = wanted - available
            if missing:
                click.echo(
                    f"Error: unknown Amazon account(s): {', '.join(sorted(missing))}. "
                    f"Available: {', '.join(sorted(available))}",
                    err=True,
                )
                sys.exit(1)
            amazon_accounts = [a for a in amazon_accounts if a.label.lower() in wanted]

        if verbose:
            labels = [a.label for a in amazon_accounts]
            click.echo(f"Amazon accounts to scrape: {', '.join(labels)}")

        try:
            enrich_result = provider.enrich_multi_account(
                month=month,
                root=root,
                amazon_accounts=amazon_accounts,
                transactions=normalized_txns,
            )
        except ImportError as exc:
            click.echo(f"Error: {exc}", err=True)
            sys.exit(1)
        except Exception as exc:
            click.echo(f"Error during Amazon enrichment: {exc}", err=True)
            sys.exit(1)

        # Print summary
        click.echo()
        click.echo("== Amazon Enrichment Summary ==")

        # Show per-account breakdown if there are multiple accounts.
        if enrich_result.account_stats and len(enrich_result.account_stats) > 1:
            for stat in enrich_result.account_stats:
                click.echo(
                    f'  Account "{stat.label}": '
                    f"{stat.orders_found} orders found, "
                    f"{stat.orders_matched} matched"
                )
            click.echo(
                f"  Total: {enrich_result.orders_found} orders, "
                f"{enrich_result.orders_matched} matched, "
                f"{enrich_result.orders_unmatched} unmatched"
            )
        else:
            click.echo(f"  Orders found:         {enrich_result.orders_found}")
            click.echo(f"  Orders matched:       {enrich_result.orders_matched}")
            click.echo(f"  Orders unmatched:     {enrich_result.orders_unmatched}")

        click.echo(f"  Cache files written:  {enrich_result.cache_files_written}")

        if enrich_result.unmatched_details:
            click.echo()
            click.echo("Unmatched orders (review manually):")
            for detail in enrich_result.unmatched_details:
                click.echo(f"  - {detail}")

        if enrich_result.warnings:
            click.echo()
            for warning in enrich_result.warnings:
                click.echo(f"Warning: {warning}")

        if enrich_result.errors:
            click.echo()
            for err in enrich_result.errors:
                click.echo(f"Error: {err}", err=True)

        click.echo()
        return

    elif source_lower == "venmo":
        from expense_tracker.enrichment.venmo import VENMO_ACCOUNTS, enrich_venmo

        venmo_accounts = None
        if venmo_account_labels:
            wanted = {label.lower() for label in venmo_account_labels}
            available = {a["label"].lower() for a in VENMO_ACCOUNTS}
            missing = wanted - available
            if missing:
                click.echo(
                    f"Error: unknown Venmo account(s): {', '.join(sorted(missing))}. "
                    f"Available: {', '.join(sorted(available))}",
                    err=True,
                )
                sys.exit(1)
            venmo_accounts = [a for a in VENMO_ACCOUNTS if a["label"].lower() in wanted]

        try:
            result = enrich_venmo(
                month=month,
                transactions=txn_dicts,
                cache_dir=cache_dir,
                auth_dir=root / ".auth",
                accounts=venmo_accounts,
            )
        except ImportError as exc:
            click.echo(f"Error: {exc}", err=True)
            sys.exit(1)
        except Exception as exc:
            click.echo(f"Error during Venmo enrichment: {exc}", err=True)
            sys.exit(1)

        click.echo()
        click.echo("== Venmo Enrichment Summary ==")
        click.echo(f"  Venmo transactions:   {result['venmo_transactions']}")
        click.echo(f"  Matched to bank:      {result['matched']}")
        click.echo(f"  Cache files written:  {result['cache_written']}")
        click.echo()
        return

    else:
        click.echo(f"Error: Unknown source: {source!r}", err=True)
        sys.exit(1)

    # Print summary (for Target and other dict-returning providers)
    click.echo()
    click.echo(f"== {source.title()} Enrichment Summary ==")
    click.echo(f"  Orders scraped:       {result['orders_scraped']}")
    click.echo(f"  Orders matched:       {result['orders_matched']}")
    click.echo(f"  Cache files written:  {result['cache_files_written']}")
    if result.get("skipped_gift_card", 0) > 0:
        click.echo(f"  Gift card (skipped):  {result['skipped_gift_card']}")
    click.echo()


def _read_csv_transactions(csv_path: Path) -> list:
    """Read a CSV file and return a list of Transaction objects.

    Args:
        csv_path: Path to the CSV file.

    Returns:
        List of Transaction objects parsed from the CSV.

    Raises:
        KeyError: If a required column is missing.
        Exception: For other CSV parsing errors.
    """
    import csv as csv_mod
    from datetime import date as date_cls
    from decimal import Decimal

    from expense_tracker.models import Transaction

    transactions = []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv_mod.DictReader(f)
        for row in reader:
            txn = Transaction(
                transaction_id=row["transaction_id"],
                date=date_cls.fromisoformat(row["date"]),
                merchant=row["merchant"],
                description=row["description"],
                amount=Decimal(row["amount"]),
                institution=row["institution"],
                account=row["account"],
                category=row["category"],
                subcategory=row["subcategory"],
                is_return=row["is_return"].lower() == "true",
                is_recurring=row.get("is_recurring", "false").lower() == "true",
                split_from=row["split_from"],
                source=row.get("source", ""),
            )
            transactions.append(txn)
    return transactions


def _find_month_csvs(output_dir: Path) -> list[Path]:
    """Find all month CSV files in the output directory.

    Matches files named ``YYYY-MM.csv`` (e.g. ``2025-07.csv``) and excludes
    files with suffixes like ``-corrected`` (e.g. ``2025-07-corrected.csv``).

    Args:
        output_dir: Directory to search for CSV files.

    Returns:
        Sorted list of Path objects for matching CSV files.
    """
    month_csv_pattern = re.compile(r"^\d{4}-\d{2}\.csv$")
    csvs = [p for p in output_dir.iterdir() if p.is_file() and month_csv_pattern.match(p.name)]
    return sorted(csvs)


@cli.command()
@click.option(
    "--month", default=None, help="Target month in YYYY-MM format (upserts only that month)."
)
@click.option(
    "--all", "push_all", is_flag=True, default=False, help="Clear sheet and push all months."
)
@click.option("--verbose", is_flag=True, default=False, help="Detailed progress output.")
def push(month: str | None, push_all: bool, verbose: bool) -> None:
    """Push processed transaction data to Google Sheets.

    \b
    With --month: replaces ONLY that month's data (other months untouched).
    With --all: clears the entire sheet and rewrites all months.
    No flags: same as --all.

    \b
    Examples:
      expense push --month 2026-02      # upsert February only
      expense push --all                # full rewrite
    """
    _configure_logging(verbose, debug=False)

    if month is not None:
        try:
            month = _validate_month(month)
        except click.BadParameter as exc:
            click.echo(f"Error: {exc.format_message()}", err=True)
            sys.exit(1)

    if month is not None and push_all:
        click.echo("Error: --month and --all are mutually exclusive.", err=True)
        sys.exit(1)

    root = Path.cwd()

    # Load configuration
    try:
        from expense_tracker.config import load_config

        config = load_config(root)
    except FileNotFoundError as exc:
        click.echo(
            f"Error: {exc}. Run 'expense init' to create the project structure.",
            err=True,
        )
        sys.exit(1)
    except Exception as exc:
        click.echo(f"Error loading configuration: {exc}", err=True)
        sys.exit(1)

    # Check if sheets config exists
    if config.sheets is None:
        click.echo(
            "Error: Google Sheets is not configured. Add a [sheets] section to config.toml.",
            err=True,
        )
        sys.exit(1)

    if not config.sheets.spreadsheet_id:
        click.echo(
            "Error: spreadsheet_id is not set in the [sheets] section of config.toml.",
            err=True,
        )
        sys.exit(1)

    output_dir = root / config.output_dir

    # Determine which CSV files to read
    if month is not None:
        # --month: only read that month's CSV (upsert mode)
        target_csv = output_dir / f"{month}.csv"
        if not target_csv.exists():
            click.echo(
                f"Error: Output file not found: {target_csv}\n"
                f"Run 'expense process --month {month}' first.",
                err=True,
            )
            sys.exit(1)
        csv_files = [target_csv]
    else:
        # --all or default: read everything (full rewrite)
        csv_files = _find_month_csvs(output_dir)

    if not csv_files:
        click.echo(
            f"Error: No month CSV files found in {output_dir}.\n"
            "Run 'expense process --month YYYY-MM' first.",
            err=True,
        )
        sys.exit(1)

    if verbose:
        click.echo(f"Found {len(csv_files)} month file(s):")
        for f in csv_files:
            click.echo(f"  {f.name}")

    # Read and combine transactions from all CSV files
    transactions = []
    for csv_path in csv_files:
        try:
            file_txns = _read_csv_transactions(csv_path)
            if verbose:
                click.echo(f"  {csv_path.name}: {len(file_txns)} transactions")
            transactions.extend(file_txns)
        except KeyError as exc:
            click.echo(
                f"Error: CSV file {csv_path.name} is missing required column: {exc}",
                err=True,
            )
            sys.exit(1)
        except Exception as exc:
            click.echo(f"Error reading {csv_path.name}: {exc}", err=True)
            sys.exit(1)

    # Sort all transactions by date
    transactions.sort(key=lambda t: (t.date, t.institution, t.amount))

    if verbose:
        click.echo(f"Total: {len(transactions)} transactions across {len(csv_files)} month(s)")

    # Push to Google Sheets
    try:
        from expense_tracker.sheets import push_to_sheets

        rows_written = push_to_sheets(
            transactions=transactions,
            config=config.sheets,
            root=root,
            month=month,  # None = full rewrite, "YYYY-MM" = upsert
        )
    except ImportError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)
    except FileNotFoundError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)
    except Exception as exc:
        click.echo(f"Error pushing to Google Sheets: {exc}", err=True)
        sys.exit(1)

    # Print summary
    sheet_url = f"https://docs.google.com/spreadsheets/d/{config.sheets.spreadsheet_id}"
    click.echo()
    click.echo(f"Successfully pushed {rows_written} transactions to Google Sheets")
    click.echo(f"  Months: {', '.join(f.stem for f in csv_files)}")
    click.echo(f"  Worksheet: {config.sheets.worksheet_name}")
    click.echo(f"  URL: {sheet_url}")
    click.echo()


@cli.command()
@click.option("--month", required=True, help="Target month in YYYY-MM format.")
@click.option(
    "--transaction-id",
    "transaction_ids",
    multiple=True,
    help="Transaction ID of the row to update (repeatable).",
)
@click.option(
    "--row",
    "row_numbers",
    multiple=True,
    type=int,
    help="Absolute sheet row number to update (repeatable; header is row 1).",
)
@click.option("--category", default=None, help="New top-level category.")
@click.option("--subcategory", default=None, help="New subcategory.")
@click.option("--merchant", default=None, help="New merchant value.")
@click.option("--description", default=None, help="New description value.")
@click.option("--source", default=None, help="New retailer source tag, e.g. Amazon.")
@click.option(
    "--recurring/--no-recurring",
    "is_recurring",
    default=None,
    help="Set or clear the recurring flag.",
)
@click.option(
    "--dry-run", is_flag=True, default=False, help="Preview changes without writing anything."
)
@click.option(
    "--local-only",
    is_flag=True,
    default=False,
    help="Update only output/YYYY-MM.csv (skip Google Sheets).",
)
@click.option(
    "--sheet-only",
    is_flag=True,
    default=False,
    help="Update only Google Sheets (skip the local CSV).",
)
@click.option("--verbose", is_flag=True, default=False, help="Show per-row changes.")
def update(
    month: str,
    transaction_ids: tuple[str, ...],
    row_numbers: tuple[int, ...],
    category: str | None,
    subcategory: str | None,
    merchant: str | None,
    description: str | None,
    source: str | None,
    is_recurring: bool | None,
    dry_run: bool,
    local_only: bool,
    sheet_only: bool,
    verbose: bool,
) -> None:
    """Update specific rows in place without reprocessing a whole month.

    Rows are selected by --transaction-id (stable) or --row (the row number
    you see in the sheet). Only the fields you pass are changed; everything
    else in the row is left alone. The edit is mirrored to the local
    output/YYYY-MM.csv by default so a later `expense push` keeps it.

    \b
    Examples:
      expense update --month 2026-06 --row 42 --category "Personal Care" --subcategory Cosmetics
      expense update --month 2026-06 --transaction-id 1a2b3c4d5e6f --dry-run
      expense update --month 2026-07 --transaction-id 1a2b3c4d5e6f --source Target
    """
    _configure_logging(verbose, debug=False)

    try:
        month = _validate_month(month)
    except click.BadParameter as exc:
        click.echo(f"Error: {exc.format_message()}", err=True)
        sys.exit(1)

    if not transaction_ids and not row_numbers:
        click.echo("Error: provide at least one --transaction-id or --row selector.", err=True)
        sys.exit(1)
    if local_only and sheet_only:
        click.echo("Error: --local-only and --sheet-only are mutually exclusive.", err=True)
        sys.exit(1)
    if local_only and row_numbers:
        click.echo(
            "Error: --row requires the sheet; use --transaction-id with --local-only.",
            err=True,
        )
        sys.exit(1)

    root = Path.cwd()

    try:
        from expense_tracker.config import load_categories, load_config

        config = load_config(root)
        categories = load_categories(root)
    except FileNotFoundError as exc:
        click.echo(f"Error: {exc}. Run 'expense init' to create the project structure.", err=True)
        sys.exit(1)
    except Exception as exc:
        click.echo(f"Error loading configuration: {exc}", err=True)
        sys.exit(1)

    # Build the patch. Changing the category without naming a subcategory
    # clears the old (now invalid) subcategory instead of leaving it stale.
    patch: dict[str, object] = {}
    if category is not None:
        patch["category"] = category
        patch["subcategory"] = subcategory if subcategory is not None else ""
    elif subcategory is not None:
        patch["subcategory"] = subcategory
    if merchant is not None:
        patch["merchant"] = merchant
    if description is not None:
        patch["description"] = description
    if source is not None:
        patch["source"] = source
    if is_recurring is not None:
        patch["is_recurring"] = is_recurring

    if not patch:
        click.echo(
            "Error: no fields to update (pass e.g. --category or --subcategory).",
            err=True,
        )
        sys.exit(1)

    from expense_tracker.taxonomy import validate_category_choice

    ok, message = validate_category_choice(
        patch.get("category"), patch.get("subcategory"), categories
    )
    if not ok:
        click.echo(f"Error: {message}", err=True)
        sys.exit(1)

    wants_sheet = not local_only
    wants_local = not sheet_only
    csv_path = root / config.output_dir / f"{month}.csv"

    sheet_records: list[dict] = []
    if wants_sheet:
        if config.sheets is None or not config.sheets.spreadsheet_id:
            click.echo("Error: Google Sheets is not configured. Use --local-only.", err=True)
            sys.exit(1)

        from expense_tracker.sheets import (
            _authenticate,
            _get_worksheet,
            update_sheet_rows,
        )

        try:
            client = _authenticate(config.sheets, root)
            worksheet = _get_worksheet(client, config.sheets)
            sheet_records = update_sheet_rows(
                worksheet,
                patch=patch,
                month=month,
                transaction_ids=transaction_ids,
                row_numbers=row_numbers,
                dry_run=dry_run,
            )
        except (ValueError, KeyError, IndexError) as exc:
            click.echo(f"Error: {exc}", err=True)
            sys.exit(1)
        except Exception as exc:
            click.echo(f"Error updating Google Sheets: {exc}", err=True)
            sys.exit(1)

    resolved_ids = [r["transaction_id"] for r in sheet_records if r["transaction_id"]]
    if not wants_sheet:
        resolved_ids = list(transaction_ids)

    local_updated = 0
    if wants_local and not dry_run:
        if not csv_path.exists():
            click.echo(f"Warning: {csv_path} not found; skipped local CSV update.", err=True)
        else:
            from expense_tracker.export import patch_csv_rows

            try:
                local_updated = patch_csv_rows(csv_path, {tid: patch for tid in resolved_ids})
            except Exception as exc:
                click.echo(f"Error updating {csv_path}: {exc}", err=True)
                sys.exit(1)
            if local_updated < len(resolved_ids):
                click.echo(
                    f"Warning: {len(resolved_ids) - local_updated} transaction(s) "
                    f"not found in {csv_path.name}.",
                    err=True,
                )

    # Report what happened (or what would happen, for --dry-run).
    click.echo()
    if dry_run:
        click.echo("Dry run - no changes written.")
    for record in sheet_records:
        location = f"sheet row {record['sheet_row']}"
        click.echo(f"{record['transaction_id']} ({location}):")
        if record["changes"]:
            for column, (old, new) in record["changes"].items():
                click.echo(f"  {column}: {old!r} -> {new!r}")
        else:
            click.echo("  (no changes)")
    if wants_local and not wants_sheet:
        for tid in resolved_ids:
            click.echo(f"{tid} (local CSV):")
            for column, value in patch.items():
                click.echo(f"  {column}: -> {value!r}")
    if sheet_records:
        click.echo(
            f"\n{len(sheet_records)} sheet row(s) targeted for {month} "
            f"({'no changes written' if dry_run else 'updated'})."
        )
    if wants_local and not sheet_records:
        local_status = "no changes written" if dry_run else f"{local_updated} updated"
        click.echo(f"\n{len(resolved_ids)} local row(s) targeted for {month} ({local_status}).")
    if not sheet_records and not wants_local:
        click.echo(f"No rows targeted for {month}.")


@cli.command()
@click.option(
    "--dir", "target_dir", default=".", type=click.Path(), help="Directory to initialize."
)
def init(target_dir: str) -> None:
    """Initialize a new data directory with the standard structure."""
    from expense_tracker.config import initialize

    target = Path(target_dir).resolve()

    try:
        initialize(target)
    except Exception as exc:
        click.echo(f"Error initializing project: {exc}", err=True)
        sys.exit(1)

    click.echo(f"Initialized expense tracker project in {target}")


@cli.command()
@click.option("--month", required=False, help="Target month in YYYY-MM format.")
@click.option(
    "--source",
    required=False,
    type=click.Choice(["chase", "capital-one", "elevations", "all"], case_sensitive=False),
    default="all",
    help="Bank to download from (default: all).",
)
@click.option(
    "--auth",
    "auth_only",
    required=False,
    type=click.Choice(["chase", "capital-one", "elevations"], case_sensitive=False),
    help="Interactive auth-only mode: log in and save session, no download.",
)
@click.option("--headless", is_flag=True, default=False, help="Run browser in headless mode.")
@click.option("--verbose", is_flag=True, default=False, help="Detailed progress output.")
@click.option("--debug", is_flag=True, default=False, help="Developer-level diagnostics.")
def download(
    month: str | None,
    source: str,
    auth_only: str | None,
    headless: bool,
    verbose: bool,
    debug: bool,
) -> None:
    """Download bank transaction CSVs.

    First run requires an interactive browser for login (MFA / CAPTCHA).
    Session is saved for subsequent headless runs. Credentials are read
    from Proton Pass via ``pass-cli`` (must already be logged in).

    \b
    Examples:
      expense download --month 2026-02                   # all banks
      expense download --month 2026-02 --source chase    # one bank
      expense download --auth chase                      # save session only
    """
    import asyncio

    _configure_logging(verbose, debug)

    root = Path.cwd()
    auth_dir = root / ".auth"

    if auth_only:
        # Auth-only mode: just log in and save session.
        click.echo(f"Authenticating with {auth_only}…")
        _run_auth(auth_only, root, auth_dir)
        return

    if not month:
        click.echo("Error: --month is required for download (use --auth for auth-only).", err=True)
        sys.exit(1)

    try:
        month = _validate_month(month)
    except click.BadParameter as exc:
        click.echo(f"Error: {exc.format_message()}", err=True)
        sys.exit(1)

    sources = ["chase", "capital-one", "elevations"] if source == "all" else [source.lower()]

    for src in sources:
        click.echo(f"\nDownloading {src} for {month}…")
        result = asyncio.run(_download_source(src, month, root, auth_dir, headless))
        if result:
            click.echo(f"  ✓ {result}")
        else:
            click.echo(f"  ✗ {src} download failed.")


async def _download_source(
    source: str,
    month: str,
    root: Path,
    auth_dir: Path,
    headless: bool,
) -> Path | None:
    kwargs = dict(month=month, root=root, auth_dir=auth_dir, headless=headless)
    if source == "chase":
        from expense_tracker.download.chase import download_chase

        return await download_chase(**kwargs)
    elif source == "capital-one":
        from expense_tracker.download.capital_one import download_capital_one

        return await download_capital_one(**kwargs)
    elif source == "elevations":
        from expense_tracker.download.elevations import download_elevations

        return await download_elevations(**kwargs)
    else:
        raise ValueError(f"Unknown source: {source}")


def _run_auth(bank: str, root: Path, auth_dir: Path) -> None:
    """Run interactive auth for a single bank (no download)."""
    import asyncio

    async def _auth():
        # Just run the downloader with a dummy month — it will authenticate,
        # save the session, then fail gracefully on the download step.
        # We catch the download failure silently.
        kwargs = dict(
            month="2026-01",
            root=root,
            auth_dir=auth_dir,
            headless=False,
        )
        try:
            if bank == "chase":
                from expense_tracker.download.chase import download_chase

                await download_chase(**kwargs)
            elif bank == "capital-one":
                from expense_tracker.download.capital_one import download_capital_one

                await download_capital_one(**kwargs)
            elif bank == "elevations":
                from expense_tracker.download.elevations import download_elevations

                await download_elevations(**kwargs)
        except Exception:
            pass  # Auth was the goal, download failure is expected.

    asyncio.run(_auth())
    click.echo(f"  Auth complete for {bank}.")


# ---------------------------------------------------------------------------
# Budget app database
# ---------------------------------------------------------------------------


@cli.group(name="db")
def db_group() -> None:
    """Manage the Budget app database."""


@db_group.command(name="import-history")
@click.option(
    "--db",
    "db_path",
    default="data/budget.db",
    show_default=True,
    help="Database file (relative to the project root).",
)
@click.option(
    "--from",
    "source",
    type=click.Choice(["sheet", "csv"]),
    default="sheet",
    show_default=True,
    help="Where categorized history comes from: the Google Sheet or output/*.csv.",
)
@click.option("--fresh", is_flag=True, help="Delete an existing database file first.")
def db_import_history(db_path: str, source: str, fresh: bool) -> None:
    """Load all bank CSVs and categorized history into a new database."""
    from expense_tracker import db as dbmod
    from expense_tracker.config import load_config, load_exclude_patterns
    from expense_tracker.history import import_history

    root = Path.cwd()
    config = load_config(root)
    path = root / db_path
    if fresh:
        for suffix in ("", "-wal", "-shm"):
            Path(f"{path}{suffix}").unlink(missing_ok=True)

    rows = None
    if source == "sheet":
        if config.sheets is None or not config.sheets.spreadsheet_id:
            click.echo("Error: no [sheets] config; use --from csv", err=True)
            sys.exit(1)
        from expense_tracker.sheets import fetch_rows_by_month

        rows, sheet_warnings = fetch_rows_by_month(config.sheets, root)
        for warning in sheet_warnings:
            click.echo(f"Warning: {warning}", err=True)

    conn = dbmod.connect(path)
    try:
        report = import_history(conn, config, root, load_exclude_patterns(root), rows)
    except ValueError as exc:
        click.echo(f"Error: {exc} (use --fresh)", err=True)
        sys.exit(1)
    finally:
        conn.close()

    click.echo(f"Database: {path}")
    click.echo(
        f"Bank CSVs: {report.input_files} files, {report.bank_rows_parsed} rows parsed, "
        f"{report.bank_rows_stored} distinct bank transactions"
    )
    click.echo(
        f"Categorized history ({source}): {report.output_files} months, "
        f"{report.output_rows} rows -> {report.line_items} line items"
    )
    click.echo(f"Skipped legacy double counts: {report.duplicate_rows} rows")
    click.echo(f"Rows with no matching bank CSV row (kept as-is): {report.orphan_rows}")
    click.echo(
        "Bank transactions by status: "
        + ", ".join(f"{status}={n}" for status, n in report.status_counts.items())
    )
    click.echo("")
    click.echo(
        f"{'month':8} {'source':>12} {'database':>12} {'double-count':>13} {'unexplained':>12}"
    )
    bad = 0
    for check in report.months:
        bad += check.unexplained_cents != 0
        click.echo(
            f"{check.month:8} {check.csv_cents / 100:>12,.2f} {check.db_cents / 100:>12,.2f} "
            f"{check.duplicate_cents / 100:>13,.2f} {check.unexplained_cents / 100:>12,.2f}"
        )
    if bad:
        click.echo(f"\n{bad} month(s) have unexplained differences", err=True)
        sys.exit(2)


@db_group.command(name="add-user")
@click.argument("username")
@click.option("--name", "display_name", default=None, help="Display name (defaults to username).")
@click.option("--db", "db_path", default="data/budget.db", show_default=True)
@click.password_option(help="Password (prompted if omitted).")
def db_add_user(username: str, display_name: str | None, db_path: str, password: str) -> None:
    """Create a Budget app login (or reset an existing user's password)."""
    from expense_tracker import db as dbmod
    from expense_tracker.web.auth import create_user

    conn = dbmod.connect(Path.cwd() / db_path)
    try:
        create_user(conn, username, display_name or username, password)
    except ValueError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)
    finally:
        conn.close()
    click.echo(f"User {username.strip().lower()!r} saved.")


@db_group.command(name="sync")
@click.option("--month", required=True, help="Processed month to push (YYYY-MM).")
@click.option(
    "--url",
    default="http://budget.lab",
    show_default=True,
    envvar="BUDGET_URL",
    help="Budget app base URL.",
)
@click.option(
    "--local-db",
    default=None,
    help="Apply to a local database file instead of posting to the app.",
)
def db_sync(month: str, url: str, local_db: str | None) -> None:
    """Push output/<month>.csv (with enrichment splits) into the Budget app.

    Needs BUDGET_API_TOKEN in the environment when posting to the app.
    """
    import getpass

    from expense_tracker.config import load_config
    from expense_tracker.sync import apply_payload, build_payload

    try:
        month = _validate_month(month)
    except click.BadParameter as exc:
        click.echo(f"Error: {exc.format_message()}", err=True)
        sys.exit(1)
    root = Path.cwd()
    try:
        payload, warnings = build_payload(load_config(root), root, month)
    except FileNotFoundError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)
    for warning in warnings:
        click.echo(f"Warning: {warning}", err=True)

    if local_db:
        from expense_tracker import db as dbmod

        conn = dbmod.connect(root / local_db)
        try:
            result = apply_payload(conn, payload, getpass.getuser())
        finally:
            conn.close()
        summary = {
            "updated": result.updated,
            "created": result.created,
            "kept_user_edits": result.kept_user_edits,
            "adopted": result.adopted,
        }
    else:
        import httpx

        token = _api_token()
        resp = httpx.post(
            f"{url.rstrip('/')}/api/sync",
            json=payload,
            headers={"Authorization": f"Bearer {token}", "X-Budget-User": getpass.getuser()},
            timeout=120,
        )
        if resp.status_code != 200:
            click.echo(f"Error: {resp.status_code} {resp.text[:200]}", err=True)
            sys.exit(1)
        summary = resp.json()
    click.echo(
        f"Synced {month}: {len(payload['groups'])} transactions sent; "
        f"{summary['updated']} updated, {summary['created']} created, "
        f"{summary['kept_user_edits']} left alone (edited in the app); "
        f"{summary.get('adopted', 0)} matched to bank-feed rows"
    )
