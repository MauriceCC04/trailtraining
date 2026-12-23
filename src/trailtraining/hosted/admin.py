"""Tasks for whoever runs the app: `python -m trailtraining.hosted.admin --help`."""

from __future__ import annotations

import argparse
import sys
from datetime import date

from trailtraining.util.errors import TrailTrainingError


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m trailtraining.hosted.admin")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("new-key", help="print a new encryption key for ENCRYPTION_KEYS")
    reset = sub.add_parser("reset-link", help="print a one-time link to choose a new password")
    reset.add_argument("email")
    sub.add_parser("reencrypt", help="re-encrypt stored credentials with the first key")
    sub.add_parser("spending", help="show this month's AI spending")
    args = parser.parse_args()

    from trailtraining.hosted.security import KeyRing, new_encryption_key

    if args.command == "new-key":
        print(new_encryption_key(f"k{date.today():%Y%m%d}"))
        return

    from trailtraining.hosted import accounts, connection
    from trailtraining.hosted.db import open_pool
    from trailtraining.hosted.settings import HostedSettings

    try:
        settings = HostedSettings.from_env()
        with open_pool(settings.database_url, max_size=2) as pool, pool.connection() as conn:
            if args.command == "reset-link":
                token = accounts.new_reset_token(conn, args.email)
                print(f"{settings.origin}/#reset={token}")
                print(f"Works once, for {accounts.RESET_HOURS} hours.", file=sys.stderr)
            elif args.command == "reencrypt":
                done = connection.reencrypt_all(conn, KeyRing(settings.encryption_keys))
                print(f"Re-encrypted {done} credential(s).")
            else:
                rows = conn.execute(
                    "SELECT coalesce(u.email, '(deleted accounts)') AS who, count(*) AS jobs, "
                    "sum(coalesce(s.spent_usd, s.held_usd)) AS usd "
                    "FROM ai_spend s LEFT JOIN users u ON u.id = s.user_id "
                    "WHERE s.created_at >= date_trunc('month', now()) GROUP BY 1 ORDER BY 3 DESC"
                ).fetchall()
                for r in rows:
                    print(f"${r['usd']:.4f}  {r['jobs']:>4} jobs  {r['who']}")
                total = sum(r["usd"] for r in rows)
                print(f"${total:.4f} of ${settings.app_monthly_usd:.2f} this month")
    except TrailTrainingError as err:
        print(f"Error: {err.message}", file=sys.stderr)
        if err.hint:
            print(f"Hint: {err.hint}", file=sys.stderr)
        raise SystemExit(1) from err


if __name__ == "__main__":
    main()
