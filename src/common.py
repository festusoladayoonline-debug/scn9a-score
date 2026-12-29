"""Shared fail-loud helpers. Code root != output root (Colab Drive persistence)."""
import hashlib, json, os, platform, shutil, sys, tempfile
from datetime import datetime, timezone
from pathlib import Path

# Bump on every code fix. Notebooks carry EXPECTED_BUILD and assert equality
# in bootstrap, so a stale notebook OR stale extracted code fails loud instead
# of silently running old code (the nb03 failure mode, 27 Dec 2026).
PACKAGE_BUILD = "2026-12-29"
CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("SCN9A_OUTPUT_ROOT", CODE_ROOT)).expanduser()

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

def sha256_text(s): return hashlib.sha256(s.encode()).hexdigest()

def require(cond, msg):
    if not cond: raise SystemExit(f"FAIL-LOUD: {msg}")

def versions():
    out = {}
    for name in ["numpy","pandas","scipy","sklearn","rdkit","torch","matplotlib","requests"]:
        try:
            m = __import__(name); out[name] = getattr(m, "__version__", "unknown")
        except Exception as e: out[name] = f"NOT INSTALLED ({e})"
    return out

def copy_local_to_dest(tmp, dest):
    """Copy a locally-written file to dest (possibly Drive FUSE) and verify
    size. shutil.copyfile, NOT copy2: copystat (timestamps/permissions) can
    fail on Drive FUSE. Direct writes/seeks on Drive are avoided for large
    or binary files."""
    dest = Path(dest); dest.parent.mkdir(parents=True, exist_ok=True)
    # Copy to a temp name in the SAME directory, verify, then os.replace:
    # a disconnect mid-copy can never truncate the previous good file
    # (e.g. the only best checkpoint) on Drive.
    staging = dest.with_name(dest.name + f".tmp{os.getpid()}")
    try:
        shutil.copyfile(tmp, staging)
        require(staging.stat().st_size == Path(tmp).stat().st_size,
                f"copy size mismatch {tmp} -> {staging}")
        os.replace(staging, dest)
    finally:
        if staging.exists(): staging.unlink()
    return dest

def write_text_atomic(dest, text):
    with tempfile.NamedTemporaryFile("w", suffix=".tmp", delete=False) as f:
        f.write(text); tmp = f.name
    try: return copy_local_to_dest(tmp, dest)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def write_bytes_atomic(dest, data):
    with tempfile.NamedTemporaryFile("wb", suffix=".tmp", delete=False) as f:
        f.write(data); tmp = f.name
    try: return copy_local_to_dest(tmp, dest)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def _json_default(o):
    # numpy scalars -> native (was: default=str turned metrics into strings);
    # anything else unknown fails loud instead of being stringified.
    if hasattr(o, "item"): return o.item()
    if isinstance(o, (set, tuple)): return list(o)
    raise TypeError(f"manifest value not JSON-serialisable: {type(o)} {o!r}")
def manifest(stage, data):
    d = {"stage": stage, "package_build": PACKAGE_BUILD,
         "utc": datetime.now(timezone.utc).isoformat(),
         "python": sys.version, "platform": platform.platform(),
         "package_versions": versions(), "output_root": str(ROOT), **data}
    out = ROOT/"results"/f"{stage}_manifest.json"
    text = json.dumps(d, indent=2, default=_json_default, allow_nan=False)
    write_text_atomic(out, text)
    print(text); return d

def read_manifest(stage):
    """Manifest dict or None (missing/corrupt -> None, caller decides)."""
    p = ROOT/"results"/f"{stage}_manifest.json"
    if not p.exists(): return None
    try: return json.loads(p.read_text())
    except Exception: return None

def require_file(p, hint=""):
    p = Path(p); require(p.exists() and p.stat().st_size > 0, f"missing/empty {p}. {hint}"); return p
