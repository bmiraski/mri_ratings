"""Check that every basketball game of the season made it into the ratings.

Re-reads the live schedule feed, diffs it against the cache the build uses, and
confirms each played game is in the final fit and in the published numbers.
Writes ``notes/game_audit/<YYYY-MM>.md`` - one file per month, the checkpoint -
and exits 1 if a game is missing or counted twice.

Run:  PYTHONPATH=src python3 scripts/audit_bb_games.py [--season 2027] [--offline]
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mri.ingest import bb_registry  # noqa: E402
from mri.ratings import bb_game_audit  # noqa: E402

warnings.simplefilter("ignore")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--season", type=int, default=bb_registry.CURRENT_SEASON)
    parser.add_argument("--offline", action="store_true", help="audit the cache only; do not re-read the feed")
    args = parser.parse_args()

    result = bb_game_audit.run(args.season, ROOT / "docs" / "basketball" / "basketball.json",
                               live=False if args.offline else None)
    report = bb_game_audit.render(result)
    out = ROOT / "notes" / "game_audit" / f"{result['today']:%Y-%m}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report)
    print(report)
    print(f"wrote {out.relative_to(ROOT)}")
    return 1 if any(f["level"] == "error" for f in result["findings"]) else 0


if __name__ == "__main__":
    sys.exit(main())
