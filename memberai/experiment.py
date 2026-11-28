"""Summarize assignment and click-through by experiment arm."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3


def summarize(database):
    uri = Path(database).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        rows = connection.execute("""
            WITH exposed AS (
                SELECT user, json_extract(response, '$.variant') AS arm,
                    json_extract(response, '$.fallback') AS fallback,
                    EXISTS (SELECT 1 FROM clicks WHERE exposure = exposures.id) AS clicked
                FROM exposures
            )
            SELECT arm, COUNT(DISTINCT user), COUNT(*), SUM(clicked), COUNT(fallback)
            FROM exposed GROUP BY arm
        """).fetchall()
    return {arm: dict(users=users, exposures=total, clicked_exposures=clicked,
                      exposure_ctr=clicked / total, fallback_exposures=fallbacks)
            for arm, users, total, clicked, fallbacks in rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("database", nargs="?", default="events.sqlite")
    print(json.dumps(summarize(parser.parse_args().database), indent=2))
