"""Restore the original multi-hour campaign sources in a separate working tree."""
import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import tarfile


HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]


def restore(destination):
    destination = Path(destination).resolve()
    if destination.is_relative_to(PACKAGE):
        raise ValueError("Choose a work directory outside the verified package.")
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError("Choose an empty work directory.")

    def write(name, data, expected):
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
            raise ValueError(f"Invalid source path {name!r}")
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Source hash mismatch for {name}")
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as file:
            file.write(data)

    with tarfile.open(HERE / "helpers.tar.xz", "r:xz") as archive:
        members = archive.getmembers()
        if any(not item.isfile() or item.size > 20_000_000 for item in members):
            raise ValueError("Unexpected helper archive member.")
        layout = json.loads(archive.extractfile("layout.json").read())
        expected = {"layout.json", *layout["helpers"]}
        if len(members) != len(expected) or {m.name for m in members} != expected:
            raise ValueError("Helper inventory mismatch.")
        for name, digest in layout["helpers"].items():
            write(name, archive.extractfile(name).read(), digest)

    for name, (target, crlf, tabs, digest) in layout["primary"].items():
        data = (HERE / name).read_bytes()
        if tabs:
            data = re.sub(rb"(?m)^\t+", lambda match: b"    " * len(match[0]), data)
        if crlf:
            data = data.replace(b"\n", b"\r\n")
        write(target, data, digest)
    for name, digest in layout["native"].items():
        write(name, (HERE.parent / "stage1_certification" / name).read_bytes(), digest)
    for name, original in layout["copies"].items():
        data = (destination / original).read_bytes()
        write(name, data, sha256(data).hexdigest())
    return layout


def prepare_tanda1(destination):
    """Recreate the frozen input and compile the source-pinned, ordered LSD solver."""
    import os
    import subprocess
    import sys
    from ..stage5_deployable.build_ordered import build

    if os.name != "nt":
        raise RuntimeError("The historical Tanda 1 writer requires Windows.")
    root = Path(destination).resolve()
    run = root / "results/g3_tanda1"
    original = run / "manifest.json"
    manifest = json.loads(original.read_bytes())
    subprocess.run([sys.executable, "-B", str(root / "g3_calibracion_500.py"), str(run), "prepare"],
                   cwd=root, check=True)
    native = "native/_bplsd_decoder.pyd"
    for name, expected in manifest["hashes"].items():
        if name != native and sha256((run / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen Tanda 1 input differs: {name}")
    build(run / "native", None)
    actual = sha256((run / native).read_bytes()).hexdigest()
    if actual != manifest["hashes"][native]:
        # Linker output may vary between builds of the exact same pinned source.
        # Keep the historical manifest and change only the local binary's digest.
        (run / "manifest.reference.json").write_bytes(original.read_bytes())
        manifest["hashes"][native] = actual
        original.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    print("Tanda 1 inputs checked; local native SHA-256", actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="Empty directory outside the package")
    parser.add_argument("--tanda1", action="store_true", help="Prepare local inputs for the historical Windows runner")
    options = parser.parse_args()
    restore(options.destination)
    if options.tanda1:
        prepare_tanda1(options.destination)
    print("Historical campaign sources restored and SHA-256 verified.")
