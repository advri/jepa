"""
session_budget.py

Time-boxing helper for running long jobs inside a hard-limited Colab session
(e.g. the free-tier ~5h GPU runtime cap).

Design note: this does NOT try to checkpoint *inside* PyTorch training steps.
The vjepa2 training loop (app/vjepa/train.py) already checkpoints once per
epoch (CHECKPOINT_FREQ = 1 in the unpatched file). This helper's only job is
to make sure a subprocess launched via `python -m app.main ...` is stopped
*before* Colab kills the whole runtime, with enough buffer left over to copy
logs to Drive / sync W&B -- a hard external kill by Colab itself leaves no
chance to do any of that.

Because vjepa2 only checkpoints on epoch boundaries, keep the config's
`optimization.epochs` (and `ipe` / iterations-per-epoch, if the config
exposes it) small-and-many rather than few-and-large when running under this
guard -- otherwise a mid-epoch cutoff throws away that whole epoch's progress.
Check whichever config you actually use for the exact field names; they can
differ between the V-JEPA2 and V-JEPA2.1 config trees.
"""
from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass, field
from typing import List


@dataclass
class SessionBudget:
    hard_limit_minutes: float = 300.0      # Colab free-tier GPU ceiling; raise for Pro/Pro+
    safety_buffer_minutes: float = 20.0    # reserved for flush / drive copy / wandb sync
    _start: float = field(default_factory=time.time, repr=False)

    def elapsed_minutes(self) -> float:
        return (time.time() - self._start) / 60.0

    def remaining_minutes(self) -> float:
        """Usable minutes left, already net of the safety buffer."""
        return self.hard_limit_minutes - self.safety_buffer_minutes - self.elapsed_minutes()

    def should_stop(self) -> bool:
        return self.remaining_minutes() <= 0

    def status_line(self) -> str:
        r = self.remaining_minutes()
        return (
            f"[SessionBudget] elapsed={self.elapsed_minutes():.1f}min  "
            f"usable_remaining={max(r, 0):.1f}min  "
            f"(hard_limit={self.hard_limit_minutes:.0f}min, buffer={self.safety_buffer_minutes:.0f}min)"
        )

    def run_bounded(self, cmd: List[str], **kwargs) -> int:
        """
        Run `cmd` as a subprocess, capped to whatever usable time is left in
        this session. Returns the process return code, or -1 if either (a)
        there was no time left to even start, or (b) it was killed for
        running out of budget.

        A -1 from (b) is an EXPECTED outcome of a long job under a hard
        session limit, not a crash: vjepa2 checkpoints every epoch on its
        own schedule regardless of how this subprocess was terminated, so
        the checkpoint on disk as of the last completed epoch is intact.
        Re-run the exact same `--fname` config next session; the training
        loop resumes from `folder` in that config on its own (verify this
        against app/vjepa/utils.py::load_checkpoint in your checkout before
        relying on it for a long unattended run -- see
        colab_lib.setup_utils.inspect_resume_logic).
        """
        remaining_s = max(0.0, self.remaining_minutes() * 60.0)
        print(self.status_line())
        if remaining_s <= 0:
            print("[SessionBudget] no time left in this session; not launching.")
            return -1
        print(f"[SessionBudget] launching with a {remaining_s / 60:.1f}min ceiling: {' '.join(cmd)}")
        # Explicit capture, not fd inheritance: a subprocess whose stdout isn't
        # a tty (true here -- a Jupyter/Colab kernel's own stdout is a pipe, so
        # this child's is too) gets block-buffered by Python by default, and
        # anything still sitting in that buffer at an abnormal exit is lost --
        # which is exactly why earlier runs of this showed a returncode with
        # zero output above it. Capturing here and printing explicitly, after
        # the process has actually finished, sidesteps that regardless of how
        # it exited.
        try:
            proc = subprocess.run(
                cmd, timeout=remaining_s, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, **kwargs,
            )
            if proc.stdout:
                print(f"----- child stdout+stderr ({len(proc.stdout.splitlines())} lines) -----")
                print(proc.stdout)
                print("----- end child output -----")
            else:
                print("[SessionBudget] child produced no output at all (not even on stderr) "
                      "-- if returncode is nonzero, this points at a signal/crash below the "
                      "Python level (segfault, OOM-killed, driver crash) rather than a caught "
                      "Python exception, which would normally print a traceback here.")
            print(f"[SessionBudget] process exited on its own with code {proc.returncode}")
            return proc.returncode
        except subprocess.TimeoutExpired as e:
            if e.output:
                print(f"----- child stdout+stderr before the ceiling hit ({len(e.output.splitlines())} lines) -----")
                print(e.output)
                print("----- end child output -----")
            print(
                f"[SessionBudget] hit the {remaining_s / 60:.1f}min ceiling for this session -- "
                f"stopped cleanly. Re-run the same command in your next session to resume."
            )
            return -1


def format_budget_markdown(budgets_used: List[SessionBudget]) -> str:
    """Small human-readable summary across sessions, for a notebook cell / README log."""
    lines = ["| session | elapsed (min) |", "|---|---|"]
    for i, b in enumerate(budgets_used, 1):
        lines.append(f"| {i} | {b.elapsed_minutes():.1f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    # Self-test: no GPU / vjepa2 / network needed.
    b = SessionBudget(hard_limit_minutes=1.0 / 60.0 * 6, safety_buffer_minutes=0.0)  # ~6s window
    print(b.status_line())
    rc = b.run_bounded(["python3", "-c", "import time; time.sleep(30)"])
    assert rc == -1, "expected the bounded run to be killed by the ceiling"
    print("OK  SessionBudget.run_bounded stops a long-running process at the ceiling")
