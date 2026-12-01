"""Verify that all package manifests match the requested release tag."""

import sys
import tomllib
from pathlib import Path


root = Path(__file__).resolve().parents[1]
versions = {}
for manifest, section in [
    ("Cargo.toml", ("workspace", "package")),
    ("crates/core/Cargo.toml", ("package",)),
    ("crates/api/Cargo.toml", ("package",)),
    ("bindings/r/src/rust/Cargo.toml", ("package",)),
    ("pyproject.toml", ("project",)),
]:
    data = tomllib.loads((root / manifest).read_text(encoding="utf-8"))
    for key in section:
        data = data[key]
    versions[manifest] = data["version"]

description = "bindings/r/DESCRIPTION"
for line in (root / description).read_text(encoding="utf-8").splitlines():
    if line.startswith("Version: "):
        versions[description] = line.split(": ", 1)[1]
        break
else:
    raise SystemExit(f"{description} is missing Version")

version = sys.argv[1].removeprefix("v") if len(sys.argv) > 1 else versions["Cargo.toml"]
failed = [f"{path} has {value}, expected {version}" for path, value in versions.items() if value != version]
if failed:
    raise SystemExit("\n".join(failed))
print(version)
