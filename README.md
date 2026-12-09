# Expense Tracker

A Python CLI tool for multi-account household expense tracking and categorization. This is **v3** — a fresh rewrite from the ground up.

## What It Does

- **Multi-bank CSV parsing** — Imports and normalizes transaction exports from Chase, Capital One, and Elevations Credit Union
- **Deduplication** — Detects and removes duplicate transactions across accounts and import runs
- **Item-level enrichment** — Splits Amazon, Target, and Venmo charges into their line items (scraped order history) so a $214 Amazon charge becomes groceries, kids' clothes, and pet food
- **AI-primary categorization** — Merchant/product rules (`rules.toml`) run first; Claude categorizes the long tail, constrained to the `categories.toml` taxonomy
- **Correction-based learning** — `expense learn` turns your corrections into rules so the same merchant is categorized correctly next time
- **Recurring detection** — Flags subscriptions and bills from history
- **Monthly reporting** — Exports categorized CSVs and upserts each month into Google Sheets for pivot-table analysis

## Monthly Workflow

1. Download each bank's CSV export by hand into `input/<account>/`. (Banks'
   bot detection defeats scripted download, so `expense download` isn't used.)
2. In Claude Code, say **"new files are ready"** — the `monthly-close` skill
   runs the rest with confirmation gates:
   `expense enrich` → `expense process` → review → `expense learn` → `expense push`.

The design document is [`docs/architecture.md`](docs/architecture.md).

## Setup

```bash
# Clone the repo
git clone git@github.com:LavieX/expense-tracker.git
cd expense-tracker

# Create a virtual environment and install in dev mode
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

```bash
expense --help
expense process --month 2026-10 --verbose     # categorize a month -> output/2026-10.csv
expense learn --original output/2026-10.csv --corrected output/2026-10-corrected.csv
expense push --month 2026-10                  # upsert one month into Google Sheets
expense update --month 2026-10 --row 42 --category "Personal Care" --subcategory Cosmetics
```

## Development

```bash
make test    # pytest
make lint    # ruff check + ruff format --check (ruff is pinned in pyproject.toml)
```

## License

MIT
