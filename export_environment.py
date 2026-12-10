from __future__ import annotations

import importlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PREFIX = Path(sys.prefix).resolve()
ENV_NAME = os.environ.get("CONDA_DEFAULT_ENV", PREFIX.name)


def find_conda() -> str:

    candidates = [
        os.environ.get("CONDA_EXE"),
        shutil.which("conda"),
        str(PREFIX.parent.parent / "Scripts" / "conda.exe"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    raise RuntimeError(
        "Could not find conda. Activate the Conda environment in this terminal "
        "and run this script again."
    )


def export_conda_specification(conda: str) -> Path:
    output = ROOT / "environment.yml"
    try:
        result = subprocess.run(
            [conda, "env", "export", "--prefix", str(PREFIX), "--no-builds"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        lines = [line for line in result.stdout.splitlines()
                 if not line.startswith("prefix:")]
        output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"Conda CLI export failed ({error}); using conda-meta records.")
        write_specification_from_metadata(output)
    print(f"Created {output}")
    return output


def write_specification_from_metadata(output: Path) -> None:
    metadata_dir = PREFIX / "conda-meta"
    records = [json.loads(path.read_text(encoding="utf-8"))
               for path in metadata_dir.glob("*.json")]
    if not records:
        raise RuntimeError(f"No Conda package records found under {metadata_dir}")

    conda_names = {record["name"].lower().replace("_", "-")
                   for record in records}
    conda_specs = sorted({
        f'{record["name"]}={record["version"]}={record["build"]}'
        for record in records
        if record.get("name") and record.get("version") and record.get("build")
        and "pypi" not in str(record.get("channel", "")).lower()
        and "pypi" not in str(record.get("build", "")).lower()
    })

    requirements = subprocess.run(
        [sys.executable, "-m", "pip", "freeze", "--all"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.splitlines()
    pip_specs = []
    for requirement in requirements:
        match = re.match(r"([A-Za-z0-9_.-]+)", requirement)
        if not match:
            pip_specs.append(requirement)
            continue
        normalized = match.group(1).lower().replace("_", "-").replace(".", "-")
        if normalized not in conda_names:
            pip_specs.append(requirement)

    channel_names = set()
    for record in records:
        channel = str(record.get("channel", ""))
        match = re.search(r"conda\.anaconda\.org/([^/]+)", channel)
        if match:
            channel_names.add(match.group(1))
        elif "repo.anaconda.com/pkgs/" in channel:
            channel_names.add("defaults")
    channels = sorted(channel_names) or ["defaults"]

    lines = [f"name: {ENV_NAME}", "channels:"]
    lines.extend(f"  - {channel}" for channel in channels)
    lines.append("dependencies:")
    lines.extend(f"  - {spec}" for spec in conda_specs)
    if pip_specs:
        lines.append("  - pip:")
        lines.extend(f"      - {spec}" for spec in pip_specs)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_conda_pack():
    try:
        conda_pack = importlib.import_module("conda_pack")
    except ImportError:
        print("Installing conda-pack into the active environment...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "conda-pack"],
            check=True,
        )
        importlib.invalidate_caches()
        conda_pack = importlib.import_module("conda_pack")
    return conda_pack


def pack_environment(conda_pack) -> Path:
    output = ROOT / f"{ENV_NAME}-windows.zip"
    conda_pack.pack(
        prefix=str(PREFIX),
        output=str(output),
        format="zip",
        force=True,
    )
    print(f"Created {output}")
    return output


def main() -> None:
    print(f"Environment: {ENV_NAME}")
    print(f"Python prefix: {PREFIX}")
    ROOT.mkdir(parents=True, exist_ok=True)

    conda = find_conda()
    conda_pack = load_conda_pack()
    export_conda_specification(conda)
    pack_environment(conda_pack)
    print("Environment export and packaging completed.")


if __name__ == "__main__":
    main()
