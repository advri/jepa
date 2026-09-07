"""
setup_utils.py

Idempotent setup steps for running the jepa-optimization diagnostics/curriculum
patches against a real facebookresearch/vjepa2 checkout on Colab. Everything
here is safe to re-run across sessions (checks before it acts), since Colab's
disk resets but Drive-persisted paths don't.

Nothing in this file makes network calls to fbaipublicfiles.com / github.com
by itself failing silently -- every network step prints what it did or why it
skipped, so a re-run is easy to audit.
"""
from __future__ import annotations

import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

PLACEHOLDER = "/path/to/jepa-optimization"
VJEPA2_REPO_URL = "https://github.com/facebookresearch/vjepa2.git"


# --------------------------------------------------------------------------
# 1. Unpack the jepa-optimization code (this is YOUR research code -- the zip
#    you already have locally -- not something this script downloads).
# --------------------------------------------------------------------------
def extract_jepa_optimization_zip(zip_path: str, dest_dir: str) -> str:
    dest = Path(dest_dir)
    marker = dest / "diagnostics" / "vi_diagnostics.py"
    if marker.exists():
        print(f"[setup] {dest} already has diagnostics/ -- skipping re-extraction "
              f"(delete the folder if you want a clean unzip).")
        return str(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    if not marker.exists():
        # zip may have an extra top-level folder; find it and flatten one level
        candidates = list(dest.glob("*/diagnostics/vi_diagnostics.py"))
        if candidates:
            inner = candidates[0].parent.parent
            for item in inner.iterdir():
                shutil.move(str(item), str(dest / item.name))
            shutil.rmtree(inner)
    assert marker.exists(), f"extraction didn't produce {marker}; check the zip's internal layout"
    print(f"[setup] extracted jepa-optimization code to {dest}")
    return str(dest)


# --------------------------------------------------------------------------
# 2. Every patch / hook file in the zip has a hardcoded
#    `/path/to/jepa-optimization` placeholder (by design, per INTEGRATION.md)
#    -- point it at wherever you actually extracted the zip on this machine.
# --------------------------------------------------------------------------
def fix_placeholder_paths(
    search_roots: Iterable[str],
    real_path: str,
    placeholder: str = PLACEHOLDER,
    extensions: Tuple[str, ...] = (".py",),
) -> List[str]:
    changed = []
    for root in search_roots:
        for path in Path(root).rglob("*"):
            if path.suffix not in extensions or not path.is_file():
                continue
            try:
                text = path.read_text()
            except (UnicodeDecodeError, OSError):
                continue
            if placeholder in text:
                path.write_text(text.replace(placeholder, real_path))
                changed.append(str(path))
    print(f"[setup] rewrote '{placeholder}' -> '{real_path}' in {len(changed)} file(s)")
    for c in changed:
        print(f"   - {c}")
    return changed


# --------------------------------------------------------------------------
# 3. Clone (or update) the real vjepa2 checkout.
# --------------------------------------------------------------------------
def clone_or_update_vjepa2(dest_dir: str, repo_url: str = VJEPA2_REPO_URL) -> str:
    dest = Path(dest_dir)
    if (dest / ".git").exists():
        print(f"[setup] {dest} already a git checkout -- fetching latest main "
              f"(NOTE: if you already applied the patch here, `pull` can conflict; "
              f"see apply_integration_patch's dry-run check below before re-running training).")
        subprocess.run(["git", "-C", str(dest), "fetch", "origin", "main"], check=True)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", repo_url, str(dest)], check=True)
        print(f"[setup] cloned {repo_url} -> {dest}")
    return str(dest)


# --------------------------------------------------------------------------
# 4. Apply the diagnostics/curriculum patch, with an explicit, loud fallback
#    if the patch no longer applies cleanly (upstream vjepa2 changed since
#    the patch was authored). See vjepa_integration/INTEGRATION.md.
# --------------------------------------------------------------------------
def apply_integration_patch(
    vjepa2_dir: str,
    patch_path: str,
    fallback_reference_path: Optional[str] = None,
    target_relpath: str = "app/vjepa/train.py",
) -> str:
    """
    Returns one of: "patched", "fallback_overwrite", "already_applied".
    """
    vjepa2_dir = Path(vjepa2_dir)
    target = vjepa2_dir / target_relpath

    # both part1_diagnostics.patch and parts3_4_curriculum.patch (and the combined
    # patch) tag every block they add with a "jepa-optimization" comment -- a
    # simple, robust idempotency check regardless of which variant was applied.
    if "jepa-optimization" in target.read_text():
        print(f"[setup] {target} already contains patch markers -- not re-applying.")
        return "already_applied"

    dry = subprocess.run(
        ["patch", "-p1", "--dry-run", "-i", str(Path(patch_path).resolve())],
        cwd=str(vjepa2_dir), capture_output=True, text=True,
    )
    if dry.returncode == 0:
        real = subprocess.run(
            ["patch", "-p1", "-i", str(Path(patch_path).resolve())],
            cwd=str(vjepa2_dir), capture_output=True, text=True,
        )
        print(real.stdout)
        if real.returncode != 0:
            print(real.stderr)
            raise RuntimeError("dry-run succeeded but the real patch apply failed -- inspect by hand.")
        print(f"[setup] applied {patch_path} cleanly to {target}")
        return "patched"

    print("[setup] WARNING: patch did not apply cleanly (dry-run failed):")
    print(dry.stdout)
    print(dry.stderr)
    if fallback_reference_path is None:
        raise RuntimeError(
            "Patch failed and no fallback_reference_path was given. Upstream vjepa2/app/vjepa/train.py "
            "has likely drifted since this patch was authored -- reconcile by hand: diff "
            f"{patch_path} against the current {target}."
        )
    backup = target.with_suffix(target.suffix + ".pre_patch_backup")
    shutil.copy(target, backup)
    shutil.copy(fallback_reference_path, target)
    print(
        f"[setup] FALLBACK USED: could not apply the patch, so {target} was fully overwritten "
        f"with {fallback_reference_path} instead (a complete pre-patched reference copy). "
        f"Original backed up to {backup}.\n"
        f"[setup] IMPORTANT: this fallback may silently drop any upstream vjepa2 changes made "
        f"to train.py after the reference file was authored. Diff {backup} against "
        f"{fallback_reference_path} yourself before trusting a real run."
    )
    return "fallback_overwrite"


def inspect_resume_logic(vjepa2_dir: str) -> None:
    """
    Prints whatever app/vjepa/utils.py says about loading a checkpoint on
    startup, so you can eyeball whether re-running the same --fname config
    across sessions actually resumes (rather than silently restarting from
    scratch each time you hit the SessionBudget ceiling).
    """
    path = Path(vjepa2_dir) / "app" / "vjepa" / "utils.py"
    if not path.exists():
        print(f"[setup] {path} not found -- skipping resume-logic check.")
        return
    text = path.read_text()
    idx = text.find("def load_checkpoint")
    if idx == -1:
        print("[setup] couldn't find load_checkpoint() in app/vjepa/utils.py -- check by hand.")
        return
    print("[setup] app/vjepa/utils.py::load_checkpoint (first ~40 lines) --")
    print("\n".join(text[idx:].splitlines()[:40]))


# --------------------------------------------------------------------------
# 5. Checkpoints -- skip re-download if already cached on Drive.
# --------------------------------------------------------------------------
CHECKPOINTS = {
    # smallest first -- good defaults for a Colab GPU budget
    "vjepa2_1_vitb_384": "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt",   # 80M
    "vjepa2_vitl_256": "https://dl.fbaipublicfiles.com/vjepa2/vitl.pt",                             # 300M
    "vjepa2_1_vitl_384": "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt",    # 300M
}


def download_checkpoint(name: str, dest_dir: str) -> str:
    if name not in CHECKPOINTS:
        raise KeyError(f"unknown checkpoint '{name}', options: {list(CHECKPOINTS)}")
    url = CHECKPOINTS[name]
    dest = Path(dest_dir) / Path(url).name
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[setup] {dest} already downloaded ({dest.stat().st_size / 1e6:.0f} MB) -- skipping.")
        return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[setup] downloading {url} -> {dest} (this can take a while on first run) ...")
    urllib.request.urlretrieve(url, dest)
    print(f"[setup] done: {dest.stat().st_size / 1e6:.0f} MB")
    return str(dest)


# --------------------------------------------------------------------------
# 6. Your own small clip folder -> a CSV manifest. The exact column
#    convention (delimiter, whether a label column is required) is a
#    property of src/datasets/data_manager.py's VideoDataset loader in
#    YOUR checkout -- inspect_video_csv_format() prints that loader's
#    source so you can confirm before trusting this function's default guess.
# --------------------------------------------------------------------------
def build_video_csv_manifest(
    video_dir: str,
    out_csv: str,
    extensions: Tuple[str, ...] = (".mp4", ".avi", ".mov", ".webm"),
    dummy_label: int = 0,
    delimiter: str = " ",
) -> str:
    paths = sorted(
        str(p.resolve()) for p in Path(video_dir).rglob("*")
        if p.suffix.lower() in extensions
    )
    if not paths:
        raise FileNotFoundError(f"no video files with extensions {extensions} found under {video_dir}")
    with open(out_csv, "w") as f:
        for p in paths:
            f.write(f"{p}{delimiter}{dummy_label}\n")
    print(f"[setup] wrote {len(paths)} clip paths to {out_csv} "
          f"(dummy_label={dummy_label} on every row -- pretraining is self-supervised and "
          f"ignores it, but VERIFY the column format below before trusting this).")
    return out_csv


def inspect_video_csv_format(vjepa2_dir: str) -> None:
    """Print the actual CSV-parsing logic from your checkout so you can confirm
    build_video_csv_manifest's guessed format (space-delimited, dummy integer
    label) actually matches, rather than trusting it blind."""
    candidates = list(Path(vjepa2_dir).glob("src/datasets/*.py"))
    hits = []
    for c in candidates:
        text = c.read_text()
        if "class VideoDataset" in text:
            hits.append((c, text))
    if not hits:
        print("[setup] couldn't find a VideoDataset class under src/datasets/ -- check by hand: "
              f"{[str(c) for c in candidates]}")
        return
    for c, text in hits:
        idx = text.find("class VideoDataset")
        print(f"[setup] {c} --")
        print("\n".join(text[idx:].splitlines()[:60]))
        print()
