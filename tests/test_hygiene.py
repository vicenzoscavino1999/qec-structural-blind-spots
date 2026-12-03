"""Check the entire distribution, including decompressed data and relative native includes."""
import ast
import getpass
import gzip
from hashlib import sha256
import importlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import platform
import re
import sys


def check(root):
    local_paths = re.compile(r"(?i)(?:\b[a-z]:[\\/]|\\\\[A-Za-z0-9_.-]+[\\/](?=[A-Za-z0-9_$.-])|file:" + r"//|"
                             r"/(?:home|Users|mnt|private|workspace|tmp)/)")
    # Discover identifiers locally without shipping a workstation name.
    generic = {"root", "user", "users", "admin", "administrator", "runner", "localhost", "public"}
    names = {name.casefold() for name in (Path.home().name, getpass.getuser(), platform.node())
             if len(name) >= 4 and name.casefold() not in generic}
    private_names = [re.compile(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", re.I) for name in names]

    def clean(text):
        return not local_paths.search(text) and not any(pattern.search(text) for pattern in private_names)

    def inspect_text(path, rel, raw, include_root):
        text = raw.decode("utf-8-sig")
        if path.suffix == ".tex":
            # These are TeX row breaks in a matrix/substack and a set-builder
            # colon followed by a derivative. Preserve scanning of filenames and comments.
            bs=chr(92)
            for suffix in ("V_"+bs+"gamma", "L_U"+bs+"end{pmatrix}", "y"+bs+"cap"):
                text=text.replace(bs*2+suffix," "+suffix)
            text=text.replace(bs+"in f:"+bs+"partial e",bs+"in f : "+bs+"partial e")
        assert clean(text), f"Machine-specific path or identifier in {rel}"
        if path.suffix == ".py":
            for node in ast.walk(ast.parse(text)):
                if not isinstance(node, ast.Call) or not node.args:
                    continue
                name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
                arg = node.args[0]
                if name in {"Path", "open"} and isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    assert not any(cls(arg.value).is_absolute() for cls in (PurePosixPath, PureWindowsPath)), rel
        if path.suffix in {".cpp", ".hpp"}:
            for name in re.findall(r'(?m)^\s*#include\s+"([^"]+)"', text):
                include = (path.parent / name).resolve()
                if not include.is_file() and path.parent.name == "b3_certificacion":
                    include = (include_root / name).resolve()
                assert include.is_file() and (include.is_relative_to(root) or include.is_relative_to(include_root)), (rel, name)

    from src.core.extracts import input_manifest
    manifest = input_manifest()
    assert {p.name for p in (root / "data").iterdir()} == set(manifest) | {"manifest.json"}
    for name, record in manifest.items():
        assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in record["sources"].values()), name
        assert sha256((root / "data" / name).read_bytes()).hexdigest() == record["sha256"], name

    # dist/ holds the distribution archives. The inventory cannot hash itself.
    inventory = json.loads((root / "MANIFEST_SHA256.json").read_bytes())
    scanned = {}
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if rel.parts[0] == "dist":
            continue
        assert not path.is_symlink() and "__pycache__" not in rel.parts and clean(rel.as_posix()), rel
        if path.is_dir():
            continue
        assert path.stat().st_size <= 20_000_000 and path.suffix not in {".pyc", ".pyo"}, rel
        raw = path.read_bytes()
        if rel.as_posix() != "MANIFEST_SHA256.json":
            scanned[rel.as_posix()] = {"bytes": len(raw), "sha256": sha256(raw).hexdigest()}
        if path.suffix == ".gz":
            raw = gzip.decompress(raw)
        if path.suffix in {".pdf", ".png"}:
            # The manuscript and every figure are hash-anchored in the data manifest.
            # Inspect metadata and PDF text. Compressed raster pixels have no path semantics.
            from src.core.extracts import extract
            import subprocess
            published=extract("paper_inputs")
            known={entry["path"]:entry["sha256"] for figure in published["figures"] for entry in figure["files"].values()}
            known.update(published["published"])
            assert sha256(raw).hexdigest() == known[path.name],rel
            if path.suffix == ".pdf":
                assert raw.startswith(b"%PDF-")
                text=subprocess.check_output(["pdftotext",str(path),"-"]).decode("utf8")
                metadata=subprocess.check_output(["pdfinfo",str(path)]).decode("utf8",errors="replace")
                assert clean(text) and clean(metadata),rel
            else:
                from PIL import Image
                with Image.open(path) as image:
                    assert image.format == "PNG" and clean(str(image.info)),rel
                    image.verify()
            continue
        if rel.as_posix() == "src/full_campaigns/helpers.tar.xz":
            continue  # Its individual files and imports are checked below.
        inspect_text(path, rel, raw, root / "src/stage1_certification")

    different = sorted(name for name in scanned.keys() | inventory.keys()
                       if scanned.get(name) != inventory.get(name))
    assert not different, f"Package inventory mismatch: {different}"
    # The historical scripts use flat imports and verify hashes of their original
    # source bytes. Exercise that layout outside the live package namespace.
    import subprocess
    from tempfile import TemporaryDirectory
    from src.full_campaigns.prepare import restore
    with TemporaryDirectory() as temporary:
        campaign = Path(temporary).resolve()
        layout = restore(campaign)
        assert clean(json.dumps(layout))
        for path in campaign.rglob("*"):
            if path.is_file():
                rel = path.relative_to(campaign)
                assert clean(rel.as_posix()) and path.stat().st_size <= 20_000_000
                inspect_text(path, rel, path.read_bytes(), campaign)
        output = subprocess.check_output([sys.executable, "-B", str(Path(__file__).resolve()),
                                          str(campaign)], cwd=campaign, text=True)
        campaign_imports = int(output.strip())
    imported = 0
    for path in sorted((root / "src").rglob("*.py")):
        relative = path.relative_to(root)
        if relative.parts[:2] == ("src","full_campaigns") and relative.as_posix() not in {
                "src/full_campaigns/__init__.py", "src/full_campaigns/prepare.py"}:
            continue  # Imported above from the reconstructed, hash-checked layout.
        parts = list(relative.with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        module = importlib.import_module(".".join(parts))
        assert Path(module.__file__).resolve() == path.resolve(), parts
        imported += 1
    return f"0 local paths, bytecode caches or files >20 MB; {len(scanned)} package files by size and SHA-256; {len(manifest)} data hashes; {imported} public and {campaign_imports} historical imports"

def import_campaign(campaign):
    """Import the actual campaign modules in their original search path."""
    from importlib.util import module_from_spec, spec_from_file_location
    import os
    sys.path.insert(0, str(campaign))
    count = 0
    for path in sorted([*campaign.glob("*.py"), *campaign.glob("b3_certificacion/*.py")]):
        name = ".".join(path.relative_to(campaign).with_suffix("").parts)
        module = importlib.import_module(name)
        assert Path(module.__file__).resolve() == path
        count += 1
    # This historical writer uses the Windows locking API. The source and
    # its dependencies are also inspected on other platforms.
    if os.name == "nt":
        path = campaign / "results/g3_tanda1/run_tanda1.py"
        spec = spec_from_file_location("run_tanda1", path)
        runner = module_from_spec(spec)
        spec.loader.exec_module(runner)
        assert Path(runner.__file__).resolve() == path
        count += 1
    return count


if __name__ == "__main__":
    print(import_campaign(Path(sys.argv[1]).resolve()))
