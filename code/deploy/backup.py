# Excerpt from Tamrat Damtew's private portfolio-agent repository (full source on request).
# © 2026 Tamrat Damtew. All rights reserved.

"""Nightly backup of the app's state (run on the droplet by portfolio-backup.timer).

Backs up what can't be recreated:
  jobs.db           the job tracker
  agent.db          agent memory + runs paused for approval
  gmail_token.json  the Gmail sign-in (avoids redoing OAuth after a restore)
The vector index (data/chroma) is skipped: the app rebuilds it from knowledge/.

The databases are live and in WAL mode, so copying the files could capture a
half-written state. sqlite3's backup API takes a consistent snapshot while the
app keeps running. Each snapshot is integrity-checked before it is kept.

Standard library only: runs on the host's python3, nothing to install.
"""

from __future__ import annotations

import argparse
import gzip
import shutil
import sqlite3
import sys
import tarfile
import tempfile
from datetime import UTC, datetime
from pathlib import Path

DATABASES = ("jobs.db", "agent.db")
# Viewing snapshots also carry the vector index (public knowledge only). The
# nightly backup skips it: the app rebuilds it from knowledge/.
VIEW_DATABASES = ("chroma/chroma.sqlite3",)
FILES = ("gmail_token.json",)


def snapshot(source: Path, target: Path) -> None:
    """Consistent copy of a live SQLite database, verified before use."""
    src = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    dst = sqlite3.connect(target)
    try:
        src.backup(dst)
        result = dst.execute("PRAGMA integrity_check").fetchone()[0]
        if result != "ok":
            raise RuntimeError(f"{source.name}: integrity check failed: {result}")
    finally:
        dst.close()
        src.close()


def build_archive(
    data_dir: Path, archive: Path, *, include_files: bool = True, for_viewing: bool = False
) -> Path:
    """Snapshot the databases (and, unless excluded, the other files) into archive."""
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp)
        for name in DATABASES + (VIEW_DATABASES if for_viewing else ()):
            if (data_dir / name).is_file():
                snapshot(data_dir / name, staged / Path(name).name)
        for name in FILES if include_files else ():
            if (data_dir / name).is_file():
                shutil.copy2(data_dir / name, staged / name)
        if not any(staged.iterdir()):
            raise RuntimeError(f"nothing to back up in {data_dir}")

        partial = archive.with_suffix(".partial")
        with gzip.open(partial, "wb") as gz, tarfile.open(fileobj=gz, mode="w") as tar:
            for item in sorted(staged.iterdir()):
                tar.add(item, arcname=item.name)
        partial.chmod(0o600)
        partial.rename(archive)  # only complete archives get the real name
    return archive


def run(data_dir: Path, out_dir: Path, keep_days: int) -> Path:
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    archive = build_archive(data_dir, out_dir / f"portfolio-agent-{stamp}.tar.gz")

    # Retention: keep the newest `keep_days` archives (one per night).
    archives = sorted(out_dir.glob("portfolio-agent-*.tar.gz"))
    for old in archives[:-keep_days]:
        old.unlink()
    return archive


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("/opt/portfolio-agent/data"))
    parser.add_argument("--out-dir", type=Path, default=Path("/var/backups/portfolio-agent"))
    parser.add_argument("--keep", type=int, default=14, help="archives to keep")
    parser.add_argument(
        "--snapshot-to",
        type=Path,
        help="write a one-off snapshot of the databases + vector index ONLY (no Gmail token) "
        "to this "
        "path; nightly archives and retention are untouched (used by the PC's "
        "refresh-db-view script)",
    )
    args = parser.parse_args()
    if args.snapshot_to:
        try:
            build_archive(args.data_dir, args.snapshot_to, include_files=False, for_viewing=True)
        except Exception as exc:  # noqa: BLE001
            print(f"snapshot FAILED: {exc}", file=sys.stderr)
            return 1
        return 0
    try:
        archive = run(args.data_dir, args.out_dir, args.keep)
    except Exception as exc:  # noqa: BLE001 - report any failure to the journal
        print(f"backup FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"backup ok: {archive} ({archive.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
