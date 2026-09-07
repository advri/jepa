"""
hf_dataset.py

Reproducible data source for the toy plumbing runs (Stage A/B) and the
Stage-C downstream probe: a fixed, versioned, permissively-licensed clip set
pulled from the Hugging Face Hub instead of an ad hoc local folder -- same
clips, every machine, every session.

Two options, both below:

DEFAULT_REPO_ID = `sayakpaul/ucf101-subset` (apache-2.0, ~172MB total,
train/val/test splits of a small, pre-curated UCF101 subset, 3 classes in
this notebook's default n_clips) -- the same dataset the official HF
video-classification tutorial uses
(https://huggingface.co/docs/transformers/en/tasks/video_classification),
so it's a well-trodden, stable choice rather than an obscure one. Confirmed
directly against the dataset's HF Hub page: apache-2.0 license, 172MB total,
`train/`, `val/`, `test/` splits, `<class_name>/video_N.avi` layout. That
curation, though, specifically removes same-scene/group redundancy (the
tutorial explicitly avoids putting clips from the same recording "group" in
both train and val, to prevent leakage) -- which also means it has little
of the near-duplicate structure the richness/selection curriculum
(Part III/IV) is meant to detect and de-duplicate against.

FULL_REPO_ID = `quchenyuan/UCF101-ZIP` (all 101 classes, 13,320 clips,
~7.2GB; "the videos were not altered in any way" from the original
CRCV UCF101 release) plus that same repo's
`UCF101TrainTestSplits-RecognitionTask.zip` -- the dataset authors' own
official train/test split (split 1 of 3), not a re-derived one. This is
the harder, more complete option: 10x the classes, ~30x the clips of the
subset above, and -- because it's unmodified -- it keeps the multi-clip-
per-recording-"group" redundancy the subset was curated to remove. Use
`build_manifest_from_hf_full` / `build_labeled_probe_set_full` instead of
the `_hf` versions below for this option. License: UCF101 itself is
released for research/non-commercial use (CRCV-TR-12-01); this mirror
doesn't add its own license on top.

NOTE ON "STREAMING": vjepa2's own VideoDataset (src/datasets/video_dataset.py)
reads clips through decord.VideoReader from a real local file path -- there
is no zero-disk streaming path through that loader without patching it,
which is out of scope here. What this module gives you instead is the
practical equivalent for reproducibility: a versioned, hash-addressed
download cached by huggingface_hub (re-running costs nothing after the
first pull, same as every other idempotent step in this package) plus a
DETERMINISTIC subsample -- same clips selected every time, not just the
same archive downloaded every time. Both halves matter: a fixed archive
with a random subsample would still not reproduce across runs.

Everything below except the actual network calls to the Hub
(`download_ucf101_subset`, `download_ucf101_full`) is pure local file logic
and is exercised by this file's __main__ self-test using synthetic archives
standing in for the real downloads -- those two functions need a real
Colab session (network access to huggingface.co) to verify; not reachable
from an offline sandbox. In particular, `download_ucf101_full`'s exact
extracted-folder name and the split zip's internal layout are inferred from
the Hub page and the well-documented, decade-stable structure of the
official UCF101 split files, not confirmed against a live download the way
`download_ucf101_subset`'s format was -- both functions search defensively
for the expected structure rather than assuming an exact path, but re-check
the very first real run's output.
"""
from __future__ import annotations

import random
import tarfile
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

DEFAULT_REPO_ID = "sayakpaul/ucf101-subset"
DEFAULT_FILENAME = "UCF101_subset.tar.gz"
FULL_REPO_ID = "quchenyuan/UCF101-ZIP"
FULL_VIDEOS_FILENAME = "UCF-101.zip"
FULL_SPLITS_FILENAME = "UCF101TrainTestSplits-RecognitionTask.zip"
VIDEO_EXTENSIONS = (".avi", ".mp4", ".mov", ".webm")


def download_ucf101_subset(
    cache_dir: str,
    repo_id: str = DEFAULT_REPO_ID,
    filename: str = DEFAULT_FILENAME,
) -> str:
    """Downloads via huggingface_hub's own content-addressed cache (safe to
    call every session -- a re-run with the same repo_id/filename/revision
    is a no-op after the first pull) and extracts the archive once. Returns
    the path to the extracted root (the directory directly containing
    train/, val/, test/)."""
    from huggingface_hub import hf_hub_download  # local import: the rest of this
                                                    # module doesn't need the
                                                    # dependency, so its own
                                                    # self-test stays runnable
                                                    # without huggingface_hub installed.

    archive_path = hf_hub_download(
        repo_id=repo_id, filename=filename, repo_type="dataset", cache_dir=cache_dir,
    )
    extract_root = Path(cache_dir) / "extracted" / Path(filename).stem.replace(".tar", "")
    marker = extract_root / "train"
    if not marker.exists():
        extract_root.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path) as tf:
            tf.extractall(extract_root.parent)
        # the archive's own top-level folder name could vary by mirror -- find
        # whichever freshly-extracted directory actually has a train/ folder.
        candidates = [
            p for p in extract_root.parent.iterdir()
            if p.is_dir() and p != extract_root and (p / "train").exists()
        ]
        assert candidates, f"couldn't find a train/ folder after extracting {archive_path}"
        candidates[0].rename(extract_root)
    assert marker.exists(), f"expected {marker} to exist after extraction"
    print(f"[hf_dataset] {repo_id}:{filename} ready at {extract_root}")
    return str(extract_root)


def list_class_clips(root: str, split: str = "train") -> Dict[str, List[str]]:
    """{class_name: [clip_path, ...]} for root/split/<class_name>/*.{ext}"""
    split_dir = Path(root) / split
    assert split_dir.exists(), f"{split_dir} does not exist -- check `root`/`split`"
    out: Dict[str, List[str]] = {}
    for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        clips = sorted(
            str(p) for p in class_dir.iterdir()
            if p.suffix.lower() in VIDEO_EXTENSIONS
        )
        if clips:
            out[class_dir.name] = clips
    assert out, f"no video clips with extensions {VIDEO_EXTENSIONS} found under {split_dir}"
    return out


def select_deterministic_subset(
    class_clips: Dict[str, List[str]],
    n_clips: int,
    seed: int = 0,
) -> List[Tuple[str, int]]:
    """Round-robins across classes so a small n_clips still touches several
    classes rather than exhausting however alphabetically-first one class
    happens to be. Deterministic given (class_clips' contents, n_clips,
    seed) -- same selection every run. This is the second half of the
    reproducibility guarantee this module makes: a fixed archive with a
    RANDOM subsample would still not reproduce across runs; this makes the
    subsample fixed too."""
    classes = sorted(class_clips)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    rng = random.Random(seed)
    shuffled = {c: sorted(paths, key=lambda p: rng.random()) for c, paths in class_clips.items()}
    selected: List[Tuple[str, int]] = []
    cursors = {c: 0 for c in classes}
    while len(selected) < n_clips:
        progressed = False
        for c in classes:
            if cursors[c] < len(shuffled[c]):
                selected.append((shuffled[c][cursors[c]], class_to_idx[c]))
                cursors[c] += 1
                progressed = True
                if len(selected) >= n_clips:
                    break
        if not progressed:
            break  # exhausted every class before reaching n_clips
    return selected


def write_manifest(selected: List[Tuple[str, int]], out_csv: str, delimiter: str = " ") -> str:
    """Same space-delimited `path label` convention confirmed against
    VideoDataset's real CSV parsing (src/datasets/video_dataset.py,
    `pd.read_csv(..., header=None, delimiter=" ")`) -- see
    colab_lib.setup_utils.build_video_csv_manifest for the original,
    dummy-label version this supersedes when you want real labels."""
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w") as f:
        for path, label in selected:
            f.write(f"{path}{delimiter}{label}\n")
    print(f"[hf_dataset] wrote {len(selected)} rows to {out_csv}")
    return out_csv


def build_manifest_from_hf(
    cache_dir: str,
    out_csv: str,
    n_clips: int = 24,
    split: str = "train",
    seed: int = 0,
    repo_id: str = DEFAULT_REPO_ID,
    filename: str = DEFAULT_FILENAME,
) -> str:
    """One-call version for Stage A/B: download (or reuse cache) -> pick a
    fixed n_clips subsample of `split` -> write the manifest vjepa2's
    VideoDataset reads."""
    root = download_ucf101_subset(cache_dir, repo_id=repo_id, filename=filename)
    class_clips = list_class_clips(root, split=split)
    selected = select_deterministic_subset(class_clips, n_clips=n_clips, seed=seed)
    return write_manifest(selected, out_csv)


def _bank_query_split(
    class_clips: Dict[str, List[str]], n_per_class: int, seed: int,
) -> Tuple[List[str], List[int], List[str], List[int], Dict[str, int]]:
    classes = sorted(class_clips)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    rng = random.Random(seed)
    bank_paths, bank_labels, query_paths, query_labels = [], [], [], []
    for c in classes:
        paths = sorted(class_clips[c], key=lambda p: rng.random())
        n = min(n_per_class, len(paths))
        split_point = max(1, n // 2)
        for p in paths[:split_point]:
            bank_paths.append(p)
            bank_labels.append(class_to_idx[c])
        for p in paths[split_point:n]:
            query_paths.append(p)
            query_labels.append(class_to_idx[c])
    return bank_paths, bank_labels, query_paths, query_labels, class_to_idx


def build_labeled_probe_set(
    cache_dir: str,
    n_per_class: int = 8,
    seed: int = 0,
    repo_id: str = DEFAULT_REPO_ID,
    filename: str = DEFAULT_FILENAME,
) -> Tuple[List[str], List[int], List[str], List[int], Dict[str, int]]:
    """For Stage C's kNN readout: a (bank, query) split from the `val` split
    -- deliberately kept separate from whatever `split="train"` clips
    build_manifest_from_hf fed the toy training runs, so the probe set
    doesn't overlap what the encoder was (barely) trained on.
    Returns (bank_paths, bank_labels, query_paths, query_labels, class_to_idx)
    -- feed straight into colab_lib.downstream_eval.compare_conditions_paired.
    """
    root = download_ucf101_subset(cache_dir, repo_id=repo_id, filename=filename)
    class_clips = list_class_clips(root, split="val")
    return _bank_query_split(class_clips, n_per_class, seed)


# ---------------------------------------------------------------------------
# Full UCF101 (101 classes, 13,320 clips, unaltered) -- see module docstring
# for why you might want this over the small pre-curated subset above.
# ---------------------------------------------------------------------------


def download_ucf101_full(
    cache_dir: str,
    repo_id: str = FULL_REPO_ID,
    videos_filename: str = FULL_VIDEOS_FILENAME,
    splits_filename: str = FULL_SPLITS_FILENAME,
) -> Tuple[str, str]:
    """Downloads the full, unaltered UCF101 plus the dataset authors' own
    official train/test split lists (not re-derived) via huggingface_hub's
    content-addressed cache (safe to call every session). Returns
    (videos_root, splits_root): videos_root directly contains
    <class_name>/*.avi for all 101 classes; splits_root contains the
    extracted trainlist0N.txt / testlist0N.txt (searched for by name in
    parse_official_split, not assumed at a fixed depth -- the standard
    UCF101 split archive nests them one folder down, but re-hosts vary)."""
    from huggingface_hub import hf_hub_download  # see download_ucf101_subset's
                                                    # identical comment: keeps this
                                                    # module's own self-test runnable
                                                    # without huggingface_hub installed.

    videos_zip = hf_hub_download(
        repo_id=repo_id, filename=videos_filename, repo_type="dataset", cache_dir=cache_dir,
    )
    splits_zip = hf_hub_download(
        repo_id=repo_id, filename=splits_filename, repo_type="dataset", cache_dir=cache_dir,
    )

    extract_root = Path(cache_dir) / "extracted_full"
    videos_root = extract_root / "videos"
    already_extracted = videos_root.exists() and any(
        p.is_dir() for p in videos_root.iterdir()
    )
    if not already_extracted:
        videos_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(videos_zip) as zf:
            zf.extractall(videos_root)
        # the zip's own top-level folder name could vary by mirror (official
        # UCF101 conventionally extracts to "UCF-101/") -- if extraction
        # produced exactly one wrapper directory instead of <class>/ folders
        # directly, hoist its contents up one level.
        top_entries = [p for p in videos_root.iterdir()]
        if len(top_entries) == 1 and top_entries[0].is_dir():
            wrapper = top_entries[0]
            for item in wrapper.iterdir():
                item.rename(videos_root / item.name)
            wrapper.rmdir()
    class_dirs = [p for p in videos_root.iterdir() if p.is_dir()]
    assert len(class_dirs) >= 90, (
        f"expected ~101 class subfolders directly under {videos_root}, found "
        f"{len(class_dirs)} -- {videos_filename}'s internal layout may have "
        f"changed; inspect {videos_root} by hand"
    )

    splits_root = extract_root / "splits"
    if not splits_root.exists():
        with zipfile.ZipFile(splits_zip) as zf:
            zf.extractall(splits_root)

    print(f"[hf_dataset] {repo_id} ready: {len(class_dirs)} classes at {videos_root}, "
          f"splits at {splits_root}")
    return str(videos_root), str(splits_root)


def parse_official_split(splits_root: str, split_id: int = 1) -> Tuple[List[str], List[str]]:
    """Parses the UCF101 authors' own trainlist0{split_id}.txt /
    testlist0{split_id}.txt -- found by searching under splits_root rather
    than assuming a fixed path, since the standard archive nests them inside
    a `ucfTrainTestlist/` folder but re-hosts vary. Returns
    (train_relative_paths, test_relative_paths), each entry like
    "ApplyEyeMakeup/v_ApplyEyeMakeup_g08_c01.avi" (trainlist rows also carry
    a trailing integer class label in the official files; only the path is
    used here since list_class_clips_from_split re-derives the label from
    the directory name, same convention as list_class_clips)."""
    splits_root_p = Path(splits_root)
    train_candidates = list(splits_root_p.rglob(f"trainlist{split_id:02d}.txt"))
    test_candidates = list(splits_root_p.rglob(f"testlist{split_id:02d}.txt"))
    assert train_candidates, f"no trainlist{split_id:02d}.txt found under {splits_root_p}"
    assert test_candidates, f"no testlist{split_id:02d}.txt found under {splits_root_p}"

    def _read(path: Path) -> List[str]:
        return [line.split()[0].strip() for line in path.read_text().splitlines() if line.strip()]

    return _read(train_candidates[0]), _read(test_candidates[0])


def list_class_clips_from_split(videos_root: str, relative_paths: List[str]) -> Dict[str, List[str]]:
    """Same {class_name: [full_path, ...]} contract as list_class_clips, but
    restricted to exactly the clips named in relative_paths (an official
    train or test list from parse_official_split) rather than an entire
    split subdirectory -- the full dataset has no physical train/val/test
    folders, only these authors'-provided lists."""
    out: Dict[str, List[str]] = {}
    for rel in relative_paths:
        cls = rel.split("/")[0]
        out.setdefault(cls, []).append(str(Path(videos_root) / rel))
    assert out, "relative_paths was empty -- check parse_official_split's output"
    return {k: sorted(v) for k, v in out.items()}


def build_manifest_from_hf_full(
    cache_dir: str,
    out_csv: str,
    n_clips: int = 24,
    seed: int = 0,
    split_id: int = 1,
    repo_id: str = FULL_REPO_ID,
) -> str:
    """Full-UCF101 equivalent of build_manifest_from_hf: same deterministic-
    subsample/manifest contract, sourced from all 101 classes / 13,320 clips
    and the official train split instead of the small pre-curated subset's
    train/ folder."""
    videos_root, splits_root = download_ucf101_full(cache_dir, repo_id=repo_id)
    train_rel, _ = parse_official_split(splits_root, split_id=split_id)
    class_clips = list_class_clips_from_split(videos_root, train_rel)
    selected = select_deterministic_subset(class_clips, n_clips=n_clips, seed=seed)
    return write_manifest(selected, out_csv)


def build_labeled_probe_set_full(
    cache_dir: str,
    n_per_class: int = 8,
    seed: int = 0,
    split_id: int = 1,
    repo_id: str = FULL_REPO_ID,
) -> Tuple[List[str], List[int], List[str], List[int], Dict[str, int]]:
    """Full-UCF101 equivalent of build_labeled_probe_set: bank/query split
    from the official TEST list (held out from build_manifest_from_hf_full's
    TRAIN list, same non-overlap guarantee as the subset version's
    train/vs-val split)."""
    videos_root, splits_root = download_ucf101_full(cache_dir, repo_id=repo_id)
    _, test_rel = parse_official_split(splits_root, split_id=split_id)
    class_clips = list_class_clips_from_split(videos_root, test_rel)
    return _bank_query_split(class_clips, n_per_class, seed)


if __name__ == "__main__":
    # Self-test everything EXCEPT the actual Hub download (no huggingface.co
    # access assumed in this environment) -- builds a synthetic archive with
    # the exact same train/val/<class>/video_N.avi layout the real one has,
    # and drives every other function end to end against it.
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        fake_root = Path(d) / "UCF101_subset"
        for split, n_classes, n_clips in [("train", 3, 5), ("val", 3, 4)]:
            for ci in range(n_classes):
                cdir = fake_root / split / f"Class{ci}"
                cdir.mkdir(parents=True)
                for vi in range(n_clips):
                    (cdir / f"video_{vi}.avi").write_bytes(b"not a real video -- plumbing test only")

        class_clips = list_class_clips(str(fake_root), split="train")
        assert set(class_clips) == {"Class0", "Class1", "Class2"}
        assert all(len(v) == 5 for v in class_clips.values())
        print("OK  list_class_clips")

        sel = select_deterministic_subset(class_clips, n_clips=7, seed=0)
        assert len(sel) == 7
        assert {c for _, c in sel[:3]} == {0, 1, 2}, "first 3 of a round-robin should hit all 3 classes"
        assert sel == select_deterministic_subset(class_clips, n_clips=7, seed=0), \
            "same seed must give the same selection -- that's the whole reproducibility point"
        assert sel != select_deterministic_subset(class_clips, n_clips=7, seed=1), \
            "a different seed should (almost certainly) differ"
        print("OK  select_deterministic_subset is deterministic and round-robins across classes")

        out_csv = str(Path(d) / "manifest.csv")
        write_manifest(sel, out_csv)
        with open(out_csv) as f:
            lines = f.readlines()
        assert len(lines) == 7 and all(len(line.split(" ")) == 2 for line in lines)
        print("OK  write_manifest ->", lines[0].strip())

        val_clips = list_class_clips(str(fake_root), split="val")
        bank_p, bank_l, query_p, query_l, c2i = _bank_query_split(val_clips, n_per_class=4, seed=0)
        assert len(bank_p) > 0 and len(query_p) > 0
        assert set(bank_l) == set(query_l) == {0, 1, 2}
        assert c2i == {"Class0": 0, "Class1": 1, "Class2": 2}
        print(f"OK  bank/query split: {len(bank_p)} bank, {len(query_p)} query, classes={sorted(c2i)}")

        # --- full-dataset logic (parse_official_split, list_class_clips_from_split) ---
        # synthetic stand-in for the real UCF101TrainTestSplits-RecognitionTask.zip's
        # well-documented, decade-stable nesting (a ucfTrainTestlist/ folder).
        fake_videos_root = Path(d) / "videos"
        for ci, n_clips in enumerate([4, 3]):
            cdir = fake_videos_root / f"FullClass{ci}"
            cdir.mkdir(parents=True)
            for vi in range(n_clips):
                (cdir / f"v_FullClass{ci}_g{vi:02d}_c01.avi").write_bytes(b"plumbing test only")

        fake_splits_root = Path(d) / "splits"
        listdir = fake_splits_root / "ucfTrainTestlist"
        listdir.mkdir(parents=True)
        (listdir / "trainlist01.txt").write_text(
            "FullClass0/v_FullClass0_g00_c01.avi 1\n"
            "FullClass0/v_FullClass0_g01_c01.avi 1\n"
            "FullClass1/v_FullClass1_g00_c01.avi 2\n"
        )
        (listdir / "testlist01.txt").write_text(
            "FullClass0/v_FullClass0_g02_c01.avi\n"
            "FullClass1/v_FullClass1_g01_c01.avi\n"
            "FullClass1/v_FullClass1_g02_c01.avi\n"
        )

        train_rel, test_rel = parse_official_split(str(fake_splits_root), split_id=1)
        assert train_rel == [
            "FullClass0/v_FullClass0_g00_c01.avi",
            "FullClass0/v_FullClass0_g01_c01.avi",
            "FullClass1/v_FullClass1_g00_c01.avi",
        ], train_rel
        assert len(test_rel) == 3
        print("OK  parse_official_split (found the nested ucfTrainTestlist/ folder by search, "
              "stripped the trailing label from trainlist rows)")

        train_clips = list_class_clips_from_split(str(fake_videos_root), train_rel)
        assert train_clips == {
            "FullClass0": [str(fake_videos_root / "FullClass0/v_FullClass0_g00_c01.avi"),
                            str(fake_videos_root / "FullClass0/v_FullClass0_g01_c01.avi")],
            "FullClass1": [str(fake_videos_root / "FullClass1/v_FullClass1_g00_c01.avi")],
        }
        print("OK  list_class_clips_from_split")

        test_clips = list_class_clips_from_split(str(fake_videos_root), test_rel)
        full_manifest_csv = str(Path(d) / "full_manifest.csv")
        write_manifest(select_deterministic_subset(train_clips, n_clips=3, seed=0), full_manifest_csv)
        with open(full_manifest_csv) as f:
            assert len(f.readlines()) == 3
        print("OK  build_manifest_from_hf_full's non-download half (selection + write) reuses "
              "the exact same tested functions as the subset path")

        fbank_p, fbank_l, fquery_p, fquery_l, fc2i = _bank_query_split(test_clips, n_per_class=2, seed=0)
        assert len(fbank_p) > 0 and fc2i == {"FullClass0": 0, "FullClass1": 1}
        print("OK  build_labeled_probe_set_full's non-download half likewise")

    print("\nAll offline-testable hf_dataset.py logic passed. download_ucf101_subset() and "
          "download_ucf101_full() themselves need a real network call to huggingface.co to "
          "verify -- not reachable from this sandbox; re-check both in your first real Colab "
          "session (each prints what it found on extraction).")
