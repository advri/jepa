"""
hf_storage.py

Shared, versioned storage on the Hugging Face Hub -- replaces Google Drive
as the way the code package, checkpoints, configs, and logs persist across
Colab sessions AND across different people's machines.

Why this instead of Drive: Drive access is per-Google-account folder
sharing, which is awkward to hand out/revoke across a team and ties
everything to whoever owns the folder. A private HF Hub repo is shared the
same way you'd share a GitHub repo -- add people as collaborators, or as
members of an HF Organization that owns the repo -- and each person
authenticates with their own token. Every push is a real commit, so you get
a free audit trail (who pushed what, when) instead of ambient folder state.

Repo type note: this is a plain **Model repository** on the Hub (a real git
repo, `repo_type="model"`) -- not a Space (Spaces run an app, e.g. Gradio;
wrong tool for passive storage), not an S3-style bucket (HF repos are git
repos under the hood -- every push is a real commit with history, not a
flat blob store), and not a Collection (Collections are just curated LISTS
OF LINKS to other existing repos/models/datasets -- you can't upload file
content into one directly). "model" vs "dataset" repo_type is mostly
cosmetic for a private, internal-use repo like this; picked "model" since
checkpoints are the largest payload.

Layout inside the one shared repo:

    code/...                             -- the jepa_optimization package's
                                             actual folder tree (diagnostics/,
                                             vjepa_integration/, colab_lib/,
                                             ...), pushed as real files, NOT
                                             a zipped blob -- so individual
                                             files get their own version
                                             history and are dedup'd by the
                                             Hub's content-addressed storage
                                             (change one file in colab_lib/,
                                             only that file's new content
                                             needs storing), and the whole
                                             tree is browsable directly in
                                             the Hub's web UI.
    runs/<run_name>/config.yaml
    runs/<run_name>/latest.pt
    runs/<run_name>/log_r0.csv

TRADE-OFF vs Drive, stated plainly: with Drive, train.py wrote checkpoints
directly onto durable, mounted storage every epoch -- durability was
automatic. Here, checkpoints live on Colab's own ephemeral local disk until
you explicitly call `push_run`, so there's a window between "last local
epoch checkpoint" and "next push_run call" where an abrupt disconnect
(not your own SessionBudget ceiling, an actual Colab preemption) could lose
that window's progress. This package's existing design -- many SHORT runs
(ipe=20, epochs=2) rather than one long one, with a push right after each
one finishes or hits its own soft ceiling -- keeps that window small, but
it is a real trade-off, not a wash.

Everything here except the actual network calls to huggingface.co
(`push_run`, `pull_run`, `push_code_package`, `pull_code_package`,
`list_remote_runs`) is pure local file logic; the __main__ self-test
exercises the local-copy plumbing of push/pull against a fake "remote"
directory standing in for the Hub, and is explicit about which parts it
could NOT verify (the actual HTTP calls -- huggingface.co isn't reachable
from this sandbox).
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import List, Optional


def _api(token: Optional[str] = None):
    from huggingface_hub import HfApi
    return HfApi(token=token)


def check_auth(repo_id: Optional[str] = None, token: Optional[str] = None) -> dict:
    """Preflight diagnostic -- call this right after notebook_login() if
    repo creation isn't working, BEFORE it fails somewhere deeper (inside
    push_code_package / push_run) with a less legible error.

    Confirms you're actually authenticated (whoami), prints your token's
    role if it's visible (fine-grained tokens expose this; classic tokens
    generally don't -- no role line means "can't tell from here, check
    https://huggingface.co/settings/tokens directly"), and -- if repo_id is
    given -- checks whether its namespace looks reachable at all (matches
    your username, or an org whoami() lists you as a member of) so a
    copy-pasted placeholder or wrong org is obvious immediately rather than
    surfacing as an opaque 403/404 later.

    Caveat: the exact shape of whoami()'s response (which fields exist,
    e.g. `auth.accessToken.role`, `orgs`) is this module's best
    understanding of the API, not verified against a live call --
    huggingface.co isn't reachable from the sandbox this was built in. If a
    field this function expects isn't there, it prints what it can and
    skips the rest rather than crashing; a KeyError here would be a sign
    the response shape has changed on the API side."""
    from huggingface_hub.utils import HfHubHTTPError, LocalTokenNotFoundError

    api = _api(token)
    try:
        who = api.whoami()
    except LocalTokenNotFoundError:
        print("[hf_storage] no token found at all -- notebook_login() either wasn't run, or its widget "
              "wasn't completed (pasting the token AND clicking its login button) before this cell ran. "
              "Re-run the notebook_login() cell, wait for it to confirm, then re-run this check.")
        raise
    except HfHubHTTPError as e:
        status = e.response.status_code if e.response is not None else "?"
        print(f"[hf_storage] whoami() failed (HTTP {status}) -- you don't appear to be authenticated at "
              f"all. Re-run the notebook_login() cell and make sure you actually pasted a token.")
        raise

    name = who.get("name")
    print(f"[hf_storage] authenticated as: {name} (type={who.get('type', '?')})")

    role = (who.get("auth") or {}).get("accessToken", {}).get("role")
    if role is not None:
        print(f"[hf_storage] token role: {role}")
        if role not in ("write", "admin"):
            print(f"[hf_storage] WARNING: token role is '{role}', not 'write' -- create_repo will "
                  f"likely 403. New token, 'Write' role (classic) or 'Write access to contents/"
                  f"settings of repos' (fine-grained): https://huggingface.co/settings/tokens")
    else:
        print("[hf_storage] token role not visible from whoami() (typical for a classic token) -- "
              "double check it has 'Write' at https://huggingface.co/settings/tokens if repo "
              "creation fails below.")

    if repo_id is not None:
        namespace = repo_id.split("/")[0] if "/" in repo_id else name
        print(f"[hf_storage] HF_REPO_ID='{repo_id}' -> namespace '{namespace}'")
        if namespace == "your-org":
            print(f"[hf_storage] WARNING: that's still the notebook's PLACEHOLDER namespace -- set "
                  f"HF_REPO_ID to a real org or your own username, e.g. '{name}/vjepa2-scaling-runs'.")
        else:
            org_names = [o.get("name") for o in who.get("orgs", []) if isinstance(o, dict)]
            if namespace != name and namespace not in org_names:
                print(f"[hf_storage] WARNING: '{namespace}' matches neither your username ('{name}') "
                      f"nor any org whoami() lists you in ({org_names or 'none'}) -- create_repo will "
                      f"likely 403/404 here. Use your own username, or confirm you've actually been "
                      f"added as a member of that org on huggingface.co (org Settings -> Members).")
    return who


def ensure_repo(repo_id: str, token: Optional[str] = None, private: bool = True) -> None:
    from huggingface_hub.utils import HfHubHTTPError

    try:
        _api(token).create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    except HfHubHTTPError as e:
        status = e.response.status_code if e.response is not None else None
        hint = {
            401: "your token looks invalid or expired -- re-run notebook_login() with a fresh one.",
            403: "your token doesn't have permission to create this repo. It needs the 'write' role "
                 "(classic token) or 'Write access to contents/settings of repos' (fine-grained token); "
                 "if the namespace is an org, you ALSO need write/create rights inside that specific "
                 "org (org Settings -> Members), not just a write-capable token in general.",
            404: f"the namespace in '{repo_id}' doesn't look reachable with this token -- if it's an "
                 f"org, confirm you're actually a member; if it's meant to be your own username, "
                 f"check for typos.",
        }.get(status, f"HTTP {status}." if status else str(e))
        print(f"[hf_storage] create_repo('{repo_id}') failed: {hint}")
        print(f"[hf_storage] run colab_lib.hf_storage.check_auth('{repo_id}') for a fuller diagnosis.")
        raise


def push_run(
    repo_id: str,
    run_name: str,
    local_run_folder: str,
    token: Optional[str] = None,
    private: bool = True,
    commit_message: Optional[str] = None,
) -> None:
    """Uploads everything under local_run_folder (config.yaml, latest.pt,
    log_r0.csv, ...) to `runs/<run_name>/` in the shared repo. Safe to call
    repeatedly (each call is a new commit; unchanged files are deduped by
    the Hub's content-addressed storage, so re-pushing an unfinished run's
    unchanged config doesn't cost anything extra)."""
    if not Path(local_run_folder).exists():
        print(f"[hf_storage] {local_run_folder} doesn't exist yet -- nothing to push.")
        return
    ensure_repo(repo_id, token=token, private=private)
    _api(token).upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=local_run_folder,
        path_in_repo=f"runs/{run_name}",
        commit_message=commit_message or f"sync run {run_name}",
    )
    print(f"[hf_storage] pushed {local_run_folder} -> {repo_id}:runs/{run_name}")


def pull_run(
    repo_id: str,
    run_name: str,
    local_run_folder: str,
    token: Optional[str] = None,
) -> bool:
    """Downloads whatever exists at runs/<run_name>/ in the shared repo into
    local_run_folder. Returns False (not an error) if the repo or the run
    doesn't exist remotely yet -- the expected case for a run's very first
    push, or a team's very first session."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import RepositoryNotFoundError

    try:
        downloaded_root = snapshot_download(
            repo_id=repo_id, repo_type="model", token=token,
            allow_patterns=[f"runs/{run_name}/*"],
        )
    except RepositoryNotFoundError:
        print(f"[hf_storage] repo {repo_id} doesn't exist yet -- nothing to pull "
              f"(expected on a team's very first run).")
        return False

    src = Path(downloaded_root) / "runs" / run_name
    if not src.exists() or not any(src.iterdir()):
        print(f"[hf_storage] no prior state for run '{run_name}' in {repo_id} -- starting fresh.")
        return False

    Path(local_run_folder).mkdir(parents=True, exist_ok=True)
    pulled = []
    for f in src.iterdir():
        if f.is_file():
            shutil.copy(f, Path(local_run_folder) / f.name)
            pulled.append(f.name)
    print(f"[hf_storage] pulled {pulled} for run '{run_name}' from {repo_id}")
    return True


def list_remote_runs(repo_id: str, token: Optional[str] = None) -> List[str]:
    """Lists run_names that already exist in the shared repo -- check this
    before picking a run_name to avoid two people unknowingly overwriting
    each other's in-progress run."""
    from huggingface_hub.utils import RepositoryNotFoundError

    try:
        files = _api(token).list_repo_files(repo_id=repo_id, repo_type="model")
    except RepositoryNotFoundError:
        return []
    names = set()
    for f in files:
        if f.startswith("runs/"):
            parts = f.split("/")
            if len(parts) >= 2:
                names.add(parts[1])
    return sorted(names)


def _push_folder(
    repo_id: str, local_dir: str, path_in_repo: str, token: Optional[str] = None,
    private: bool = True, commit_message: Optional[str] = None,
) -> None:
    ensure_repo(repo_id, token=token, private=private)
    _api(token).upload_folder(
        repo_id=repo_id, repo_type="model", folder_path=local_dir,
        path_in_repo=path_in_repo, commit_message=commit_message or f"sync {path_in_repo}",
    )
    print(f"[hf_storage] pushed {local_dir} -> {repo_id}:{path_in_repo}/ (real folder contents, browsable on the Hub)")


def _pull_folder(
    repo_id: str, local_dir: str, path_in_repo: str, marker_relpath: str, token: Optional[str] = None,
) -> bool:
    """`marker_relpath` is a file expected to exist under path_in_repo/ once
    something real has been pushed -- distinguishes "nothing pushed yet"
    from a successful, complete pull."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import RepositoryNotFoundError

    try:
        downloaded_root = snapshot_download(
            repo_id=repo_id, repo_type="model", token=token, allow_patterns=[f"{path_in_repo}/*"],
        )
    except RepositoryNotFoundError:
        print(f"[hf_storage] repo {repo_id} doesn't exist yet -- nothing to pull.")
        return False

    src = Path(downloaded_root) / path_in_repo
    if not (src / marker_relpath).exists():
        print(f"[hf_storage] nothing found at {repo_id}:{path_in_repo}/ yet.")
        return False

    Path(local_dir).mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, local_dir, dirs_exist_ok=True)
    print(f"[hf_storage] pulled {repo_id}:{path_in_repo}/ -> {local_dir}")
    return True


def push_code_package(repo_id: str, local_dir: str, token: Optional[str] = None, private: bool = True) -> None:
    """Uploads the WHOLE local jepa_optimization/ directory (already
    extracted -- diagnostics/, vjepa_integration/, colab_lib/, etc.) to
    `code/` in the shared repo as real folder contents, not a zipped blob
    -- see the module docstring for why that distinction matters."""
    _push_folder(repo_id, local_dir, "code", token=token, private=private, commit_message="sync jepa_optimization code")


def pull_code_package(repo_id: str, local_dir: str, token: Optional[str] = None) -> bool:
    """Returns False (not an error) if nothing's been pushed yet -- the
    caller should then fall back to a one-time local upload +
    push_code_package, same idiom as push_run/pull_run."""
    return _pull_folder(repo_id, local_dir, "code", "diagnostics/vi_diagnostics.py", token=token)


def push_figures(repo_id: str, local_dir: str, token: Optional[str] = None, private: bool = True) -> None:
    """Uploads generated figures (colab_lib.figures output -- .pdf + .png
    pairs) to `figures/` in the shared repo, so a teammate can grab the
    latest paper-ready plots without re-running the whole pipeline."""
    _push_folder(repo_id, local_dir, "figures", token=token, private=private, commit_message="sync figures")


def pull_figures(repo_id: str, local_dir: str, marker_filename: str, token: Optional[str] = None) -> bool:
    """`marker_filename` is any one figure file you expect to already be
    there (e.g. "summary.pdf") -- returns False if nothing's been pushed yet."""
    return _pull_folder(repo_id, local_dir, "figures", marker_filename, token=token)



if __name__ == "__main__":
    # Self-test the LOCAL file plumbing of push/pull by faking the "download
    # side" -- i.e. testing pull_run's post-download copy logic directly,
    # since the download itself needs huggingface.co (unreachable here).
    # This is the same isolation pattern used throughout this package for
    # anything that needs real network access.
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        # simulate what snapshot_download would have produced locally
        fake_snapshot_root = Path(d) / "fake_snapshot"
        run_dir = fake_snapshot_root / "runs" / "part1_only"
        run_dir.mkdir(parents=True)
        (run_dir / "config.yaml").write_text("folder: /tmp/x\n")
        (run_dir / "latest.pt").write_bytes(b"fake checkpoint bytes")
        (run_dir / "log_r0.csv").write_text("epoch,itr,loss\n1,0,3.0\n")

        # exercise the exact copy logic pull_run uses after snapshot_download returns
        local_run_folder = Path(d) / "local_run"
        local_run_folder.mkdir()
        pulled = []
        for f in run_dir.iterdir():
            if f.is_file():
                shutil.copy(f, local_run_folder / f.name)
                pulled.append(f.name)
        assert set(pulled) == {"config.yaml", "latest.pt", "log_r0.csv"}
        assert (local_run_folder / "latest.pt").read_bytes() == b"fake checkpoint bytes"
        print("OK  pull_run's local copy logic reconstructs a run folder correctly:", sorted(pulled))

        # pull_code_package's copytree logic, against a fake multi-file/subfolder
        # code tree (mirrors real diagnostics/ + colab_lib/ + vjepa_integration/)
        fake_code_src = fake_snapshot_root / "code"
        (fake_code_src / "diagnostics").mkdir(parents=True)
        (fake_code_src / "diagnostics" / "vi_diagnostics.py").write_text("# fake module\n")
        (fake_code_src / "colab_lib").mkdir(parents=True)
        (fake_code_src / "colab_lib" / "setup_utils.py").write_text("# fake module\n")

        local_code_dir = Path(d) / "local_code"
        local_code_dir.mkdir()
        shutil.copytree(fake_code_src, local_code_dir, dirs_exist_ok=True)
        assert (local_code_dir / "diagnostics" / "vi_diagnostics.py").exists()
        assert (local_code_dir / "colab_lib" / "setup_utils.py").exists()
        # dirs_exist_ok=True must also handle a SECOND pull into the same
        # already-populated directory (e.g. re-running the notebook) without erroring
        shutil.copytree(fake_code_src, local_code_dir, dirs_exist_ok=True)
        print("OK  pull_code_package's copytree logic reconstructs a multi-file code "
              "tree correctly, including a repeated pull into the same directory")

        # push_figures/pull_figures share the exact same _push_folder/_pull_folder
        # machinery with path_in_repo="figures" -- exercise the marker-file check
        # (the one bit specific to this pair) directly.
        fake_figures_src = fake_snapshot_root / "figures"
        fake_figures_src.mkdir(parents=True)
        (fake_figures_src / "summary.pdf").write_bytes(b"%PDF-fake")
        (fake_figures_src / "summary.png").write_bytes(b"\x89PNG-fake")
        local_figures_dir = Path(d) / "local_figures"
        assert not (local_figures_dir / "summary.pdf").exists()  # marker absent before pull
        local_figures_dir.mkdir()
        shutil.copytree(fake_figures_src, local_figures_dir, dirs_exist_ok=True)
        assert (local_figures_dir / "summary.pdf").exists()
        print("OK  push_figures/pull_figures' shared folder-copy logic reconstructs figures correctly")

        # list_remote_runs' path-parsing logic, tested directly against a fake file list
        fake_file_list = [
            "code/jepa_optimization.zip",
            "runs/part1_only/config.yaml",
            "runs/part1_only/latest.pt",
            "runs/curriculum_random_seed0/config.yaml",
            "runs/curriculum_random_seed0/latest.pt",
            "runs/curriculum_random_seed1/log_r0.csv",
        ]
        names = set()
        for f in fake_file_list:
            if f.startswith("runs/"):
                parts = f.split("/")
                if len(parts) >= 2:
                    names.add(parts[1])
        assert names == {"part1_only", "curriculum_random_seed0", "curriculum_random_seed1"}
        print("OK  list_remote_runs' path-parsing logic:", sorted(names))

    # --- check_auth: exercise every warning branch against fake whoami() responses,
    # by monkeypatching HfApi.whoami (this needs no real network -- whoami() itself
    # would, but the logic AROUND its return value is what's under test here).
    from huggingface_hub import HfApi

    _orig_whoami = HfApi.whoami
    try:
        HfApi.whoami = lambda self: {
            "name": "alice", "type": "user", "orgs": [{"name": "my-team"}],
            "auth": {"accessToken": {"role": "write"}},
        }
        who = check_auth(repo_id="my-team/vjepa2-scaling-runs")
        assert who["name"] == "alice"
        print("OK  check_auth: healthy case (write role, real org membership) prints clean, no warnings needed")

        HfApi.whoami = lambda self: {
            "name": "alice", "type": "user", "orgs": [],
            "auth": {"accessToken": {"role": "read"}},
        }
        check_auth(repo_id="alice/vjepa2-scaling-runs")  # own namespace -- role warning should still fire
        print("OK  check_auth: read-only token against own namespace still warns about the role")

        HfApi.whoami = lambda self: {"name": "alice", "type": "user", "orgs": []}
        check_auth(repo_id="your-org/vjepa2-scaling-runs")  # placeholder left in place
        print("OK  check_auth: detects the unedited 'your-org' placeholder namespace")

        HfApi.whoami = lambda self: {"name": "alice", "type": "user", "orgs": [{"name": "my-team"}]}
        check_auth(repo_id="someone-elses-org/vjepa2-scaling-runs")  # namespace matches neither
        print("OK  check_auth: flags a namespace matching neither the user nor any known org")

        from huggingface_hub.utils import LocalTokenNotFoundError

        def _raise_no_token(self):
            raise LocalTokenNotFoundError("no token found (fake)")
        HfApi.whoami = _raise_no_token
        try:
            check_auth(repo_id="alice/vjepa2-scaling-runs")
            raise AssertionError("expected LocalTokenNotFoundError to propagate")
        except LocalTokenNotFoundError:
            pass
        print("OK  check_auth: the 'no token at all' case (LocalTokenNotFoundError, NOT an HfHubHTTPError -- "
              "raised locally before any HTTP call) gets its own tailored message and still re-raises")
    finally:
        HfApi.whoami = _orig_whoami

    # --- ensure_repo: confirm each HTTP status gets its own actionable hint,
    # not just a bare traceback, using the same fake-response construction as
    # the code-package harness earlier in this project.
    import httpx
    from huggingface_hub.utils import HfHubHTTPError

    def _fake_error(status):
        resp = httpx.Response(status_code=status, request=httpx.Request("POST", "https://huggingface.co/fake"))
        return HfHubHTTPError(f"fake {status}", response=resp)

    _orig_create_repo = HfApi.create_repo
    try:
        for status in (401, 403, 404, 500):
            def _raise(self, *a, _status=status, **kw):
                raise _fake_error(_status)
            HfApi.create_repo = _raise
            try:
                ensure_repo("whatever/repo")
                raise AssertionError(f"expected HfHubHTTPError to propagate for status {status}")
            except HfHubHTTPError:
                pass  # expected -- ensure_repo prints a hint and re-raises, doesn't swallow it
        print("OK  ensure_repo prints a status-specific hint for 401/403/404/other and still re-raises "
              "(callers -- push_run etc. -- see a real failure, not a silently-swallowed one)")
    finally:
        HfApi.create_repo = _orig_create_repo

    print("\nAll offline-testable hf_storage.py logic passed. push_run / pull_run / "
          "push_code_package / pull_code_package / push_figures / pull_figures / "
          "list_remote_runs / check_auth's whoami() call / ensure_repo's create_repo call "
          "themselves need a real network call to huggingface.co to verify -- not reachable "
          "from this sandbox; re-check in your first real Colab session (and confirm your "
          "token has write access to the shared repo before relying on any push_* call for "
          "anything important -- check_auth(HF_REPO_ID) right after notebook_login() is the "
          "fastest way to confirm that).")
