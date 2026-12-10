"""Build and audit a source ZIP from a committed ObjBridge release tree."""

import argparse
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="HEAD", help="Committed release revision")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/ObjBridge-source.zip")
    args = parser.parse_args()
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{args.ref}^{{commit}}"],
        cwd=ROOT, text=True,
    ).strip()

    with TemporaryDirectory(prefix="objbridge-source-") as temp:
        directory = Path(temp)
        archive_file = directory / "source.zip"
        subprocess.run([
            "git", "archive", "--format=zip", "--prefix=ObjBridge/",
            f"--output={archive_file}", commit,
        ], cwd=ROOT, check=True)
        with ZipFile(archive_file) as archive:
            for member in archive.infolist():
                if stat.S_ISLNK(member.external_attr >> 16):
                    raise ValueError(f"release archive contains a symlink: {member.filename}")
            archive.extractall(directory)
        subprocess.run(
            [sys.executable, "-m", "tools.audit_release", "--snapshot", str(directory / "ObjBridge")],
            cwd=ROOT, check=True,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as handle, archive_file.open("rb") as source:
            shutil.copyfileobj(source, handle)
    print(f"Wrote {args.output} from commit {commit}")


if __name__ == "__main__":
    main()
