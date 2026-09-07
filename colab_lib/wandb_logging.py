"""
wandb_logging.py

train.py's own CSVLogger (src/utils/logging.py) writes a real header row
(comma-delimited, confirmed by reading that class directly), so this reads
it generically with csv.DictReader instead of hardcoding a column list --
whichever of epoch/itr/loss/.../vi_gap_r1/beta_hat/curriculum_* columns are
present (depends on which patch variant, if any, is on disk) just show up.

Batch-logs the whole CSV in one pass after a run/session ends, rather than
tailing it live -- simpler and more robust for an unattended multi-hour
Colab job than a live-tailing thread, at the cost of not watching curves
update in real time. If you want live curves, open the CSV in a separate
cell with `!tail -f` instead; this function is for getting the run's full
history into W&B once it's done (or once a session's time budget runs out).
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Optional


def log_csv_history_to_wandb(
    csv_path: str,
    run,  # a wandb.Run, e.g. from wandb.init(...)
    step_key: str = "itr",
    epoch_offset_key: Optional[str] = "epoch",
    prefix: str = "",
) -> int:
    """Reads every row of csv_path and calls run.log(...) once per row.
    Returns the number of rows logged (0 if the file doesn't exist yet --
    e.g. the run died before its first log_freq flush; not an error)."""
    path = Path(csv_path)
    if not path.exists():
        print(f"[wandb] {csv_path} does not exist yet -- nothing to log.")
        return 0

    n = 0
    with open(path) as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            print(f"[wandb] {csv_path} has no header row -- unexpected, skipping.")
            return 0
        print(f"[wandb] logging {csv_path} -- columns: {reader.fieldnames}")
        for row in reader:
            record = {}
            for k, v in row.items():
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if math.isnan(fv):
                    continue  # e.g. beta_hat on the first logged step, or a disabled curriculum column
                record[f"{prefix}{k}"] = fv
            if not record:
                continue
            step = None
            if step_key in row:
                try:
                    step = int(float(row[step_key]))
                    if epoch_offset_key and epoch_offset_key in row:
                        # itr resets to 0 each epoch in this codebase's logging
                        # (see the log_stats() call site in train.py) -- fold
                        # epoch in so W&B's x-axis is monotonic across epochs.
                        ipe_guess = 10_000  # generous upper bound, just for ordering
                        step = int(float(row[epoch_offset_key])) * ipe_guess + step
                except (TypeError, ValueError):
                    step = None
            run.log(record, step=step)
            n += 1
    print(f"[wandb] logged {n} row(s) from {csv_path}")
    return n


def summarize_curriculum_columns(csv_path: str) -> None:
    """Quick sanity print: are the curriculum diagnostic columns actually
    non-NaN (i.e. curriculum.enabled was really on for this run) or all-NaN
    (curriculum was off, or you're looking at a Part-I-only patch's CSV,
    which won't have these columns at all)?"""
    path = Path(csv_path)
    if not path.exists():
        print(f"[wandb] {csv_path} does not exist yet.")
        return
    with open(path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        print(f"[wandb] {csv_path} has a header but no data rows yet.")
        return
    for col in ("vi_gap_r1", "beta_hat", "curriculum_reducible_surprise_mean", "curriculum_super_batch_size"):
        if col not in rows[0]:
            print(f"[wandb] column '{col}' not present in this CSV (patch variant without it).")
            continue
        vals = [float(r[col]) for r in rows if r[col] not in ("", "nan")]
        vals = [v for v in vals if not math.isnan(v)]
        if not vals:
            print(f"[wandb] column '{col}': all-NaN across {len(rows)} rows "
                  f"(curriculum likely disabled for this run, or not yet warmed up).")
        else:
            print(f"[wandb] column '{col}': {len(vals)}/{len(rows)} finite values, "
                  f"range [{min(vals):.4g}, {max(vals):.4g}], last={vals[-1]:.4g}")


if __name__ == "__main__":
    # Self-test with a synthetic CSV shaped exactly like the combined-patch's
    # real CSVLogger output (verified column order against a live patched
    # train.py) -- no wandb account or vjepa2 needed to check the parsing logic.
    import tempfile

    class _FakeRun:
        def __init__(self):
            self.logged = []
        def log(self, record, step=None):
            self.logged.append((step, record))

    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        f.write("epoch,itr,loss,iter-time(ms),gpu-time(ms),dataload-time(ms),"
                "vi_gap_r1,beta_hat,curriculum_reducible_surprise_mean,curriculum_super_batch_size\n")
        f.write("1,0,3.21,120,90,10,0.045,nan,0.31,8.0\n")
        f.write("1,10,3.05,118,88,9,0.041,0.012,0.29,8.0\n")
        fname = f.name

    run = _FakeRun()
    n = log_csv_history_to_wandb(fname, run)
    assert n == 2, n
    assert run.logged[0][1]["vi_gap_r1"] == 0.045
    assert "beta_hat" not in run.logged[0][1], "nan value should have been dropped, not logged as 0"
    assert run.logged[1][1]["beta_hat"] == 0.012
    print("OK  log_csv_history_to_wandb parses header + drops NaNs correctly")

    summarize_curriculum_columns(fname)
