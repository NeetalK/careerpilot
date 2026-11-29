import sys
from pathlib import Path

from app.db import connect


def main(path: str):
    sql = Path(path).read_text(encoding="utf-8")
    with connect() as conn:
        conn.execute(sql)
    print("Applied", path)


main(sys.argv[1])