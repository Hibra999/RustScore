"""Build the R source package with the shared Rust crates included."""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("dist"))
    parser.add_argument("--r", default="R", help="path to the R executable")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.out_dir.resolve()

    with tempfile.TemporaryDirectory(prefix="rustscore-r-") as directory:
        work = Path(directory)
        package = work / "rustscore"
        shutil.copytree(root / "bindings" / "r", package)
        (package / "inst").mkdir(exist_ok=True)
        shutil.copy2(root / "LICENSE", package / "inst" / "COPYRIGHTS")
        shutil.copy2(root / "crates" / "core" / "LICENSE-UNICODE", package / "inst")
        rust = package / "src" / "rust"
        for name in ("api", "core"):
            shutil.copytree(root / "crates" / name, rust / name)
        subprocess.run([args.r, "CMD", "build", "--no-build-vignettes", str(package)], cwd=work, check=True)
        archives = list(work.glob("rustscore_*.tar.gz"))
        if len(archives) != 1:
            raise RuntimeError("R CMD build did not produce one RustScore source archive")
        output.mkdir(parents=True, exist_ok=True)
        artifact = output / archives[0].name
        shutil.copy2(archives[0], artifact)
        print(artifact)


if __name__ == "__main__":
    main()
