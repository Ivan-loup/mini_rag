"""
Télécharge le corpus listé dans docs/sources.csv (les PDF ne sont pas versionnés).

    python scripts/download_docs.py            # télécharge ce qui manque
    python scripts/download_docs.py --force    # retélécharge tout

Les lignes sans URL sont des documents fournis manuellement (versionnés dans git).
"""

from __future__ import annotations

import argparse
import csv
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
UA = "Mozilla/5.0 (mini-rag corpus downloader)"


def download(url: str, dest: Path) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    if not data.startswith(b"%PDF"):
        raise ValueError("la réponse n'est pas un PDF")
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return len(data)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    errors = 0
    with (DOCS / "sources.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            dest = DOCS / row["file"]
            if not row["url"]:
                status = "ok (fourni manuellement)" if dest.exists() else "MANQUANT (à fournir manuellement)"
                errors += not dest.exists()
            elif dest.exists() and not args.force:
                status = "déjà présent"
            else:
                try:
                    status = f"téléchargé ({download(row['url'], dest) / 1e6:.1f} Mo)"
                except Exception as exc:  # noqa: BLE001 - on continue avec les autres fichiers
                    status = f"ERREUR : {exc}"
                    errors += 1
            print(f"{row['file']:<55} {status}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
