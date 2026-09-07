"""
local_dataset.py

Fully local alternative to hf_dataset.py, for Stage C's labeled kNN probe:
builds a (bank, query) split from a user-uploaded folder of clips organized
by class, instead of a Hugging Face Hub download. No huggingface_hub
import anywhere in this module, no network call to huggingface.co, nothing
pulled from or through HF at all.

For Stage A/B's *unlabeled* training clips, you don't need this module --
colab_lib.setup_utils.build_video_csv_manifest already covers "a local
folder of clips, dummy label" (pretraining is self-supervised and ignores
the label column). This module exists specifically for Stage C, which
needs real per-class labels to run a kNN readout, which that function
doesn't provide.

Reuses hf_dataset.py's _bank_query_split verbatim (pure local-file logic --
it doesn't touch huggingface_hub either; only hf_dataset.download_ucf101_subset
does, and this module never imports or calls it).

Expected layout -- upload a zip with this structure and extract it first
with extract_local_dataset below:
    <root>/<class_name>/*.{avi,mp4,mov,webm}
"""
from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

from colab_lib.hf_dataset import VIDEO_EXTENSIONS, _bank_query_split


def extract_local_dataset(zip_path: str, target_dir: str) -> str:
    """Extracts a user-uploaded zip into target_dir and returns whichever
    directory directly contains one or more <class_name>/ subfolders --
    handles the common case of one extra wrapper folder at the zip's root
    (e.g. a GitHub-style `reponame-main/` prefix)."""
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(target)

    def has_class_subdirs(p: Path) -> bool:
        return p.is_dir() and any(c.is_dir() for c in p.iterdir())

    for cand in [target] + [p for p in target.iterdir() if p.is_dir()]:
        if has_class_subdirs(cand):
            print(f"[local_dataset] using {cand}")
            return str(cand)
    raise AssertionError(
        f"no <class_name>/ subfolders found in {zip_path} after extracting to "
        f"{target_dir} -- expected <root>/<class_name>/*.{{avi,mp4,mov,webm}} inside the zip"
    )


def list_class_clips_flat(root: str) -> Dict[str, List[str]]:
    """Same contract as hf_dataset.list_class_clips's return value, but
    without the train/val split subdirectory -- root itself directly
    contains <class_name>/ subfolders."""
    root_p = Path(root)
    assert root_p.exists(), f"{root_p} does not exist"
    out: Dict[str, List[str]] = {}
    for class_dir in sorted(p for p in root_p.iterdir() if p.is_dir()):
        clips = sorted(
            str(p) for p in class_dir.iterdir()
            if p.suffix.lower() in VIDEO_EXTENSIONS
        )
        if clips:
            out[class_dir.name] = clips
    assert out, f"no video clips with extensions {VIDEO_EXTENSIONS} found under {root_p}"
    return out


def build_labeled_probe_set_from_local(
    root: str, n_per_class: int = 8, seed: int = 0,
) -> Tuple[List[str], List[int], List[str], List[int], Dict[str, int]]:
    """Local-clips equivalent of hf_dataset.build_labeled_probe_set. `root`
    should directly contain <class_name>/ subfolders (see extract_local_dataset).
    Returns (bank_paths, bank_labels, query_paths, query_labels, class_to_idx)
    -- feed straight into colab_lib.downstream_eval.compare_conditions_paired,
    same as the HF version."""
    class_clips = list_class_clips_flat(root)
    return _bank_query_split(class_clips, n_per_class, seed)


if __name__ == "__main__":
    # Self-test: build a synthetic zip with the expected <class>/*.avi
    # layout and drive extract_local_dataset + build_labeled_probe_set_from_local
    # end to end. No network access, no huggingface_hub import anywhere above.
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "src"
        for ci, n_clips in enumerate([5, 4, 6]):
            cdir = src / f"Class{ci}"
            cdir.mkdir(parents=True)
            for vi in range(n_clips):
                (cdir / f"video_{vi}.avi").write_bytes(b"not a real video -- plumbing test only")

        zip_path = str(Path(d) / "clips.zip")
        with zipfile.ZipFile(zip_path, "w") as zf:
            for p in src.rglob("*"):
                if p.is_file():
                    zf.write(p, p.relative_to(src))

        root = extract_local_dataset(zip_path, str(Path(d) / "extracted"))
        assert (Path(root) / "Class0").exists()
        print("OK  extract_local_dataset ->", root)

        class_clips = list_class_clips_flat(root)
        assert set(class_clips) == {"Class0", "Class1", "Class2"}
        assert [len(v) for v in class_clips.values()] == [5, 4, 6]
        print("OK  list_class_clips_flat")

        bank_p, bank_l, query_p, query_l, c2i = build_labeled_probe_set_from_local(
            root, n_per_class=4, seed=0)
        assert len(bank_p) > 0 and len(query_p) > 0
        assert set(bank_l) == set(query_l) == {0, 1, 2}
        assert c2i == {"Class0": 0, "Class1": 1, "Class2": 2}
        print(f"OK  build_labeled_probe_set_from_local: {len(bank_p)} bank, "
              f"{len(query_p)} query, classes={sorted(c2i)}")

        # determinism check -- same seed, same split
        again = build_labeled_probe_set_from_local(root, n_per_class=4, seed=0)
        assert bank_p == again[0] and bank_l == again[1]
        print("OK  deterministic given the same seed")

    print("\nAll local_dataset.py logic passed offline -- no huggingface_hub "
          "import, no network call, nothing pulled from or through HF.")
