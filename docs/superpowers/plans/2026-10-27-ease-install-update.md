# EASE install-by-email / update-by-email Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Install EASE once per MGH Windows laptop from a text-only emailed zip, let any study-team profile start it as an app and apply signed emailed updates (with an automatic before/after gate and one-click rollback), and keep one shared results folder per laptop.

**Architecture:** A standard-library-only Python package `ease_manager/` (it must run on a bare uv-managed Python 3.11 before any environment exists) does install, update, rollback, start and shortcuts. Versions install side by side under one root; their Python environments live in `envs/` keyed by lockfile hash and are linked into each version folder, so an update rebuilds only changed environments. A Mac-side `make_release.py` builds the signed, text-only zip. Windows-only operations go through an injectable command runner so everything is testable on macOS with a simulated root.

**Tech Stack:** Python 3.11 stdlib (zipfile, hashlib, json, base64, urllib.request, subprocess, socket, tkinter for the file picker), pure-Python Ed25519 (RFC 8032), uv ≥ 0.13.4, Windows PowerShell 5.1 for `.lnk` shortcuts, `mklink /J` junctions, Microsoft Edge app mode.

**Spec:** `docs/superpowers/specs/2026-10-27-ease-install-update-design.md`

## Global Constraints

- `ease_manager/` imports only the Python 3.11 standard library.
- uv minimum version `0.13.4` (GHSA-hq85-5cpj-mr62); Python `3.11`.
- No step may require admin rights. Windows 11 x64, Windows PowerShell 5.1 (no `&&`, no ternary).
- Root candidates, in order: `%ProgramData%\EASE`, then `%PUBLIC%\EASE`; `EASE_ROOT` env var overrides (tests). If neither is usable: stop with a plain message; per-profile mode only via explicit `--per-user`.
- Grant the local Users group by SID `*S-1-5-32-545` Modify `(OI)(CI)M` on the root (study-team-only laptops, decided by Kerun).
- Shared per laptop: `data\runs`, `data\exports`, `data\install_reports`. Per user: temp at `%LOCALAPPDATA%\EASE\tmp`, Edge profile at `%LOCALAPPDATA%\EASE\edge`.
- Package is text-only. Allowed extensions exactly: `.py .md .txt .lock .json .css .html .b64 .sig .toml`. Binary files ship as `<path>.b64`. No file > 5 MB, zip < 20 MB.
- Never packaged: `runs/ _exports/ _webapp_tmp/ _gradio_tmp/ .venv* weights/ weights_mp/ .claude/ golden/reference_local.json docs/oasis_selection.csv assets/oasis/*` (except `assets/oasis/README.md`), `*.sh *.ps1`, any media file not in the payload allowlist.
- Payload allowlist (binary → base64): `golden/fixture.mp4`, `samples/sample_face.jpg`, `samples/pre_speech.wav`, `samples/post_speech.wav`.
- Release private key: `~/.ease/release_ed25519.key` (mode 0600), never in the repo; public key committed at `ease_manager/release_pubkey.txt`.
- Assets (downloaded on the laptop, SHA-256 verified): the five OpenFace files in `weights.sha256` from `https://huggingface.co/nutPace/openface_weights/resolve/3844412b54706ed0a930b99589508ed3c101f39e/<file>`; MediaPipe `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task` sha256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` size `3758596`; one pinned gyan.dev Windows "release essentials" ffmpeg zip (exact versioned URL + SHA-256 chosen in Task 6 and frozen in the manifest).
- Every switch to a new version requires: verify_install PASS and gate PASS. Existing measurement values may only change if listed in the signed manifest's `declared_changes`.
- User-facing text is plain language, no stack traces (details go to `logs\`).
- Repo test style: plain scripts printing `✓`/`✗` and `RESULT: PASS ✅`; manager tests run with any Python 3.11 (`.venv-outcomes/bin/python`) and are added to `run_smoke_test.sh`.

## Review Focus

1. Several update zips in Downloads, renamed by the browser (`ease-2026.10.28.1 (1).zip`) → pick by the version inside the signed manifest, never by file name or date; refuse equal or older versions. (Task 5)
2. Update or start while EASE is open in another profile on the same laptop → refuse with "EASE is open in another account on this laptop…", change nothing. (Tasks 4, 5)
3. Interrupted install/update (sleep, Wi-Fi drop, window closed) → re-running finishes cleanly; `state.json` never points at a half-installed version; `.part`/`.building` leftovers are cleaned. (Tasks 2, 5)
4. Windows user names and folders with spaces/non-ASCII and OneDrive-redirected Desktop (`C:\Users\José Ramírez\OneDrive - MGB\Desktop`) → shortcuts, temp and Edge profile paths work. (Tasks 4, 5)
5. Low disk space → check free space (need ≥ 8 GB for a first install, ≥ 4 GB for an update that rebuilds an environment) before downloading or building; refuse with a plain message. (Task 5)

---

### Task 1: Signing and package manifest

**Files:**
- Create: `ease_manager/__init__.py` (empty `__all__`, `__version__` not used), `ease_manager/ed25519.py`, `ease_manager/manifest.py`
- Test: `test_manager_manifest.py`

**Interfaces:**
- Produces (`ed25519.py`): `generate_keypair() -> tuple[bytes, bytes]` (32-byte seed, 32-byte public key); `sign(seed: bytes, message: bytes) -> bytes` (64 bytes); `verify(public_key: bytes, message: bytes, signature: bytes) -> bool` (never raises on bad input).
- Produces (`manifest.py`):
  - `canonical_bytes(manifest: dict) -> bytes` = `json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")`.
  - `sign_manifest(manifest: dict, seed: bytes) -> tuple[bytes, bytes]` → (`manifest.json` bytes, `manifest.sig` bytes = base64 of signature + `b"\n"`).
  - `read_package(zip_path: Path, public_key: bytes | None) -> Package` — validates signature over the exact `manifest.json` bytes (when `public_key is None`, uses the key embedded at `ease_manager/release_pubkey.txt` inside the zip and sets `Package.trust = "first-use"`, else `"pinned"`), checks every member's SHA-256 against `manifest["files"]`, rejects absolute paths, `..`, drive letters, backslashes, duplicate names, members not listed, listed files missing, zip > 20 MB, member > 5 MB. Raises `PackageError(message: str)` with a plain-language message.
  - `Package` dataclass: `manifest: dict`, `version: str`, `version_key: tuple[int, ...]`, `trust: str`, `zip_path: Path`.
  - `extract_package(pkg: Package, dest: Path) -> None` — writes every listed file, then decodes each `manifest["payloads"]` entry (`{"golden/fixture.mp4": "golden/fixture.mp4.b64", …}`) to its binary path and deletes the `.b64`; refuses if `dest` exists and is non-empty.
  - `version_key(version: str) -> tuple[int, ...]` — `"2026.10.28.1"` → `(2026, 10, 28, 1)`; raises `PackageError` on any other shape.
- Manifest shape (format 1), produced by Task 6 and consumed by Task 5:
  `{"format":1,"app":"EASE","version":"YYYY.MM.DD.N","commit":"<short sha>","pipeline_epoch":"2026-10","declared_changes":[{"key":"voice.F0_mean_semitone","reason":"…"}],"files":{"<posix path>":"<sha256>"},"payloads":{"<binary path>":"<path>.b64"},"envs":{"main":"requirements-main.lock","face":"requirements-face.lock","voice":"requirements-outcomes.lock"},"assets":[{"name":str,"dest":"models/openface/<file>"|"models/mediapipe/face_landmarker.task"|"ffmpeg/<zip name>","url":str,"sha256":str,"size":int,"platform":"any"|"windows","extract":[member paths] (ffmpeg only)}],"python":"3.11","uv_min":"0.13.4","fixture":"golden/fixture.mp4","reference":"golden/reference_fixture.json","release_notes":"RELEASE_NOTES.md"}`

- [ ] **Step 1: Write the failing tests** — `test_manager_manifest.py`:
  - RFC 8032 §7.1 TEST 1, TEST 2 and TEST 3 vectors: `sign(seed, msg) == expected_sig` and `verify(pk, msg, sig) is True`; flipping one bit of msg or sig → `False`; `verify(b"short", …)` → `False`.
  - `canonical_bytes({"b":1,"a":"é"}) == b'{"a":"\\u00e9","b":1}'`.
  - Build a zip in a temp dir with manifest + 2 files + 1 payload; `read_package` succeeds; `extract_package` restores the binary payload byte-identical and removes the `.b64`.
  - Each of these raises `PackageError`: tampered file byte; tampered manifest (signature mismatch); member `../evil.py`; member `C:/x.py`; member not in `files`; listed file missing; wrong public key; `version_key("2026.10.28")`.
- [ ] **Step 2: Run** `.venv-outcomes/bin/python test_manager_manifest.py` → FAIL (module missing).
- [ ] **Step 3: Implement** `ed25519.py` from the RFC 8032 reference algorithm (pure Python ints, SHA-512 from hashlib), then `manifest.py` as specified.
- [ ] **Step 4: Run** the test → `RESULT: PASS ✅`.
- [ ] **Step 5: Commit** `git add ease_manager/__init__.py ease_manager/ed25519.py ease_manager/manifest.py test_manager_manifest.py && git commit -m "Manager: Ed25519 signing and verified text-only package format"`.

### Task 2: Layout, environments and downloads

**Files:**
- Create: `ease_manager/runner.py`, `ease_manager/layout.py`, `ease_manager/envs.py`, `ease_manager/fetch.py`
- Test: `test_manager_layout.py`

**Interfaces:**
- Produces (`runner.py`): `class Runner: run(self, args: list[str], *, env: dict | None = None, cwd: Path | None = None, timeout: float | None = None) -> subprocess.CompletedProcess` (text mode, utf-8, captures output, never `shell=True`); `class RecordingRunner(Runner)` for tests: records calls, returns scripted results from a `{tuple(args[:2]): CompletedProcess}` map.
- Produces (`layout.py`):
  - `class RootUnavailable(Exception)` (plain message).
  - `choose_root(per_user: bool = False) -> Path` — `EASE_ROOT` env wins; else first candidate where a test folder can be created, written, and a copied tiny script executed by the given Python; `per_user` → `%LOCALAPPDATA%\EASE`.
  - `@dataclass Paths` with fields `root, versions, envs, shared, uv_dir, python_dir, uv_cache, models, ffmpeg, manager, data, runs, exports, reports, logs, state_file` built by `paths(root: Path) -> Paths` (`state_file = root/"state.json"`, `manager = root/"manager"`, `models = shared/"models"`, `ffmpeg = shared/"ffmpeg"`, `uv_dir = shared/"uv"`, `python_dir = shared/"python"`, `uv_cache = shared/"uv-cache"`).
  - `read_state(p: Paths) -> dict` (missing → `{}`); `write_state(p: Paths, state: dict) -> None` (write `state.json.tmp`, fsync, `os.replace`).
  - `grant_users_modify(root: Path, runner: Runner) -> None` — Windows: `icacls <root> /grant *S-1-5-32-545:(OI)(CI)M /T /C /Q`; no-op elsewhere.
  - `link_dir(link: Path, target: Path, runner: Runner) -> None` — Windows: `cmd /c mklink /J <link> <target>`; elsewhere `os.symlink`; replaces an existing link, refuses to replace a real directory.
  - `free_bytes(path: Path) -> int`.
- Produces (`envs.py`): `lock_hash(lockfile: Path) -> str` (first 12 hex of SHA-256 of the bytes); `env_path(p: Paths, name: str, lockfile: Path) -> Path` = `p.envs / f"{name}-{lock_hash}"`; `uv_env(p: Paths) -> dict` (`UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR`, `UV_NO_MODIFY_PATH=1`, `UV_PYTHON_PREFERENCE=only-managed`); `ensure_env(p: Paths, uv: Path, name: str, lockfile: Path, runner: Runner) -> Path` (if missing: `uv venv --python 3.11 <target>.building` then `uv pip sync --python <target>.building/<python> <lockfile>`, then rename to target; leftover `.building` is deleted first); `env_python(env_dir: Path) -> Path` (`Scripts/python.exe` on Windows, `bin/python` elsewhere); `gc_envs(p: Paths, keep: set[Path]) -> list[Path]`.
- Produces (`fetch.py`): `fetch(url: str, dest: Path, sha256: str, size: int | None, progress: Callable[[int, int | None], None] | None = None) -> Path` (skip when `dest` already matches; download to `dest.part` with 3 retries; verify size + SHA-256; `os.replace`; on mismatch delete and raise `FetchError(plain message)`; supports `file://` URLs for tests); `extract_members(zip_path: Path, members: list[str], dest_dir: Path) -> list[Path]` (flattens to basenames).

- [ ] **Step 1: Write the failing tests** — `test_manager_layout.py` (all in a temp root via `EASE_ROOT`, `RecordingRunner` for Windows commands):
  - `paths()` fields exactly as named; `write_state` then `read_state` round-trips; a crash simulated between temp write and replace leaves the old `state.json` intact.
  - `grant_users_modify` on a fake Windows platform (monkeypatch `sys.platform = "win32"`) records exactly `["icacls", str(root), "/grant", "*S-1-5-32-545:(OI)(CI)M", "/T", "/C", "/Q"]`.
  - `link_dir` on fake Windows records `["cmd", "/c", "mklink", "/J", str(link), str(target)]`; on macOS creates a symlink; refuses to replace a real directory.
  - `lock_hash` is 12 hex chars and changes when one byte changes; `ensure_env` is skipped when the target exists; a stale `.building` dir is removed before rebuilding (RecordingRunner shows `uv venv` then `uv pip sync`).
  - `fetch` from `file://`: correct hash → file present, no `.part`; wrong hash → `FetchError`, no file, no `.part`; existing correct file → no read of the URL (count opens).
  - Path with spaces and non-ASCII (`José Ramírez/Desktop`) works for `paths`, `fetch`, `link_dir`.
- [ ] **Step 2: Run** `.venv-outcomes/bin/python test_manager_layout.py` → FAIL.
- [ ] **Step 3: Implement** the four modules as specified.
- [ ] **Step 4: Run** → `RESULT: PASS ✅`.
- [ ] **Step 5: Commit** the four modules + test.

### Task 3: Fixture clip, measure mode and the before/after gate

**Files:**
- Modify: `golden_check.py` (add `--measure CLIP --json OUT`; keep every existing mode unchanged)
- Create: `golden/fixture.mp4` (built once by `golden_check._build_fixture`, committed binary), `golden/reference_fixture.json` (recorded on this Mac from that exact file), `ease_manager/gate.py`
- Test: `test_manager_gate.py`

**Interfaces:**
- Produces (`golden_check.py`): `python golden_check.py --measure <clip> --json <out>` writes `{"values": {flat key: float}, "provenance": {...}}` using the existing `_measure` and `_provenance`; exit 0; never deletes the clip. `python golden_check.py --record-fixture` writes `golden/reference_fixture.json` from `golden/fixture.mp4` (same shape as `reference_synthetic.json`).
- Produces (`gate.py`):
  - `measure(version_dir: Path, python: Path, env: dict, fixture: Path, runner: Runner) -> dict[str, float]` — runs `<python> golden_check.py --measure <fixture> --json <tmp>` with `cwd=version_dir`; raises `GateError(plain message)` on non-zero exit (log stderr).
  - `@dataclass GateResult: ok: bool; changed: list[str]; missing: list[str]; new: list[str]; declared_changed: list[str]`.
  - `compare(old: dict, new: dict, declared: set[str], *, abs_tol: float = 1e-9, rel_tol: float = 1e-7) -> GateResult` — `ok` iff no undeclared changed and no missing; NaN == NaN.
  - `compare_reference(values: dict, reference: dict) -> GateResult` — uses `abs_tol=1e-4, rel_tol=0.01` (golden_check's cross-machine tolerances).
  - `fingerprint(values: dict) -> str` — SHA-256 over `"\n".join(f"{k}={_fmt(v)}" for k in sorted(values))` where `_fmt` is `format(v, ".6g")` and `"nan"` for NaN; first 8 hex chars, upper-case.
  - `write_report(p: Paths, version: str, values: dict, result: GateResult, kind: str) -> Path` — `data/install_reports/<version>.json` with `{"version","kind":"first-install"|"update","fingerprint","gate":{...},"platform","python","ffmpeg"}` (no user names, no paths) and copies it to `data/install_reports/current.json`.

- [ ] **Step 1: Build and commit the fixture**: run `_build_fixture` once into `golden/fixture.mp4`; confirm size < 2 MB; `python golden_check.py --record-fixture`; check `reference_fixture.json` has the same 24 legacy keys as `reference_synthetic.json` plus whatever NEW keys main currently emits.
- [ ] **Step 2: Write the failing tests** — `test_manager_gate.py`:
  - `compare` identical → ok; one legacy value +1e-6 → not ok, `changed == [key]`; same but key in `declared` → ok, `declared_changed == [key]`; key absent in new → `missing`; extra key in new → `new` and still ok; NaN vs NaN → ok.
  - `compare_reference` with a 0.5% difference → ok; 2% → not ok.
  - `fingerprint` is 8 upper-case hex, order-independent, and differs when one value changes in the 6th significant digit.
  - `measure` with a `RecordingRunner` builds exactly `[str(python), "golden_check.py", "--measure", str(fixture), "--json", <tmp>]` with `cwd=version_dir`; non-zero exit → `GateError`.
  - Real measure: `.venv/bin/python golden_check.py --measure golden/fixture.mp4 --json <tmp>` reproduces `reference_fixture.json` exactly (same machine).
- [ ] **Step 3: Run** `.venv-outcomes/bin/python test_manager_gate.py` → FAIL.
- [ ] **Step 4: Implement** the `--measure`/`--record-fixture` modes and `gate.py`.
- [ ] **Step 5: Run** the test and `.venv/bin/python golden_check.py` (existing synthetic mode still PASS) → both PASS.
- [ ] **Step 6: Commit** `golden_check.py golden/fixture.mp4 golden/reference_fixture.json ease_manager/gate.py test_manager_gate.py`.

### Task 4: Windows integration and summer-copy import

**Files:**
- Create: `ease_manager/winsys.py`, `ease_manager/summer.py`
- Test: `test_manager_winsys.py`

**Interfaces:**
- Consumes: `Runner`, `RecordingRunner` (Task 2), `Paths` (Task 2).
- Produces (`winsys.py`):
  - `desktop_dir(runner: Runner) -> Path` — Windows: PowerShell `[Environment]::GetFolderPath('Desktop')` (handles OneDrive redirection); elsewhere `~/Desktop`.
  - `create_shortcut(lnk: Path, target: Path, arguments: str, workdir: Path, runner: Runner, icon: Path | None = None) -> None` — Windows PowerShell `WScript.Shell` `CreateShortcut`; the script is passed with `-EncodedCommand` (UTF-16LE base64) so quotes/non-ASCII survive; elsewhere writes a `<name>.command` shell file (dev only).
  - `find_edge() -> Path | None` — `%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe`, then `%ProgramFiles%\…`.
  - `port_in_use(port: int) -> bool` (socket connect to 127.0.0.1).
  - `stop_stale_server(port: int, runner: Runner) -> str` — returns `"none" | "stopped" | "other_account"`: find the owning PID (`Get-NetTCPConnection -LocalPort <port> -State Listen`), stop it only if `taskkill /PID <pid> /F` succeeds (own process) **and** its command line contains `app.py` under the EASE root; access denied → `"other_account"`.
  - `open_app_window(url: str, profile_dir: Path, runner: Runner) -> subprocess.Popen | None` — Edge `--app=<url> --user-data-dir=<profile_dir> --no-first-run --no-default-browser-check`; `None` if Edge missing (caller falls back to `webbrowser.open`).
- Produces (`summer.py`):
  - `find_summer_copies(home: Path, exclude: Path) -> list[Path]` — under `Desktop`, `Downloads`, `Documents` (also OneDrive variants), depth ≤ 3, folders containing `app.py` and `face_bridge.py` and (`runs/` or `_exports/`), excluding anything under `exclude`.
  - `@dataclass ImportReport: copied: int; identical_skipped: int; renamed: int`.
  - `import_results(copy: Path, p: Paths) -> ImportReport` — copies `runs/**` → `p.runs`, `_exports/**` → `p.exports`; identical content (SHA-256) skipped; name clash with different content → `name (summer).ext`; never overwrites or deletes.
  - `retire_shortcuts(desktop: Path, copies: list[Path], runner: Runner) -> list[Path]` — renames desktop `.lnk/.cmd/.bat` whose target (read via `WScript.Shell`) or contents point into a summer copy to `EASE (old summer version - don't use)<ext>` (numbered if taken).

- [ ] **Step 1: Write the failing tests** — `test_manager_winsys.py` with fake Windows (`sys.platform="win32"` monkeypatched) and `RecordingRunner`:
  - `create_shortcut` for `C:\Users\José Ramírez\OneDrive - MGB\Desktop\Start EASE.lnk`: runner gets `powershell -NoProfile -NonInteractive -EncodedCommand <b64>`; decoding the b64 (UTF-16LE) shows the exact path and `CreateShortcut`.
  - `stop_stale_server`: own process → `"stopped"`; taskkill "Access is denied" → `"other_account"`; listener whose command line lacks `app.py` → not killed, `"other_account"`; nothing listening → `"none"`.
  - `open_app_window` argument list exactly as specified; Edge missing → `None`.
  - `find_summer_copies` finds a fake copy under `Downloads/ease-affect-test` and ignores one under the EASE root and one without `runs/`.
  - `import_results`: identical file skipped, conflicting file saved as `result-x (summer).json`, nothing overwritten; counts match.
  - `retire_shortcuts` renames only shortcuts pointing into the summer copy; a second retired one gets `EASE (old summer version - don't use) 2.lnk`.
- [ ] **Step 2: Run** `.venv-outcomes/bin/python test_manager_winsys.py` → FAIL.
- [ ] **Step 3: Implement** `winsys.py` and `summer.py`.
- [ ] **Step 4: Run** → `RESULT: PASS ✅`.
- [ ] **Step 5: Commit** the two modules + test.

### Task 5: Install / update / rollback / start / shortcuts (the CLI)

**Files:**
- Create: `ease_manager/cli.py`, `ease_manager/__main__.py`, `ease_manager/messages.py` (all user-facing strings)
- Test: `test_manager_cli.py`

**Interfaces:**
- Consumes: everything in Tasks 1–4.
- Produces: `python -m ease_manager <command>` with commands
  - `install --package ZIP [--per-user]` — first install. Order: choose root → free-space check (≥ 8 GB) → `read_package(zip, None)` (trust on first use; print the package fingerprint of `manifest.json` for Kerun) → copy `uv` into `shared/uv` and install Python 3.11 into `shared/python` (`uv python install 3.11` with `uv_env`) → grant Users modify → extract to `versions/<version>` → fetch assets for this platform into `shared/models` / `shared/ffmpeg` → link `versions/<v>/weights → shared/models/openface`, `weights_mp → shared/models/mediapipe`, `.venv/.venv-face/.venv-outcomes →` `ensure_env` results → run `verify_install.py` with the launch env → `measure` + `compare_reference` against the package's `reference_fixture.json` → `write_report(kind="first-install")` → copy `versions/<v>/ease_manager` to `manager/` → write `release_pubkey.txt` to `shared/` → write launchers → `state = {"current": v, "previous": None, "python": …, "uv": …}` → summer import for this profile → create this profile's shortcuts.
  - `update [--package ZIP]` — no ZIP: scan `~/Downloads/*.zip`, keep those whose `read_package(…, pinned key)` succeeds, choose the highest `version_key`; refuse if `≤ current`; refuse if `port_in_use(7860)`; free-space check (≥ 4 GB when any env must be built); extract to `versions/<v>.installing` → rename after linking; build only missing envs; fetch only assets whose dest is missing or mismatched; `verify_install`; `measure` old (current version) and new on the package fixture; `compare(old, new, declared)`; on PASS: `write_report(kind="update")`, copy new `ease_manager` to `manager/` (via `manager.new` + rename), `state = {"current": new, "previous": old}`, `gc_envs` keeping current+previous, delete versions other than current+previous; on any failure: delete `versions/<v>.installing`, keep state unchanged, show the plain reason and the log path.
  - `rollback` — refuses if no previous or EASE is running; swaps `current`/`previous`.
  - `start` — `stop_stale_server`; `"other_account"` → message and exit 1; else start `versions/<current>/.venv` python `app.py` with env `EASE_DATA_DIR=<data>`, `EASE_TEMP_DIR=%LOCALAPPDATA%\EASE\tmp`, `EASE_VERSION=<v>`, `EASE_INSTALL_REPORT=<reports>/current.json`, `EASE_PORT=7860`, `GRADIO_ANALYTICS_ENABLED=False`, `PATH=<shared/ffmpeg>;…`; wait ≤ 120 s for the port; `open_app_window`; when the Edge window process exits, stop the server; Edge missing → open default browser and keep a console line "Close this window to stop EASE".
  - `add-shortcuts` — creates `Start EASE`, `Update EASE`, `Roll back EASE` shortcuts on this profile's desktop pointing to the launchers; runs summer import + retire for this profile.
  - `status` — prints version, previous version, install fingerprint, root.
- Launchers written into the root at install: `Start EASE.cmd`, `Update EASE.cmd`, `Roll back EASE.cmd`, `Add EASE to my desktop.cmd`; each sets `PYTHONPATH=<root>\manager` and runs `"<python>" -m ease_manager <command>`, then `pause` only on failure. Content generated from a template in `messages.py`; paths quoted.
- Exit codes: 0 ok, 1 refused/failed (plain message printed), 2 usage. Every run logs to `logs\manager-YYYYMMDD.log` (no participant data, no clip paths).

- [ ] **Step 1: Write the failing tests** — `test_manager_cli.py`, simulated root (`EASE_ROOT=<tmp>`), `RecordingRunner` that fakes `uv`, env builds, `verify_install` and `golden_check --measure` (scripted values), packages built in-test with Task 1's `sign_manifest` and a test key:
  - install → `state.json` current = package version, launchers exist with quoted paths, `data/install_reports/current.json` has an 8-char fingerprint, Users grant command issued.
  - update picks `ease-2026.10.29.1 (1).zip` over `ease-2026.10.28.1.zip` by manifest version even when the older file is newer on disk; equal/older → refused, nothing changed.
  - update with an unsigned / foreign-key zip in Downloads → ignored; only foreign zips → "No EASE update found in Downloads".
  - update while `port_in_use` → refused with the other-account message; state unchanged.
  - gate failure (scripted changed value) → state unchanged, `.installing` removed, message names the changed marker; same change listed in `declared_changes` → switches and records `declared_changed`.
  - interrupted update (runner raises mid-env-build) → rerun completes; no `.building`/`.installing`/`.part` left.
  - unchanged lockfiles → no `uv venv` call during update; changed face lock only → exactly one env build.
  - rollback swaps `current` and `previous`; running it again swaps back (it toggles between the two kept versions); with no previous version → refused.
  - free space below threshold (monkeypatched `free_bytes`) → refused before any download.
  - `start` env contains exactly the listed variables; `other_account` → exit 1.
- [ ] **Step 2: Run** `.venv-outcomes/bin/python test_manager_cli.py` → FAIL.
- [ ] **Step 3: Implement** `cli.py`, `__main__.py`, `messages.py`.
- [ ] **Step 4: Run** → `RESULT: PASS ✅`; also run Tasks 1–4 tests.
- [ ] **Step 5: Commit**.

### Task 6: Release builder (Kerun's Mac)

**Files:**
- Create: `make_release.py`, `ease_manager/release_pubkey.txt`, `RELEASE_NOTES.md` (template), `release_changes.json` (default `[]`)
- Modify: `.gitignore` (add `dist/`)
- Test: `test_make_release.py`

**Interfaces:**
- Consumes: `sign_manifest`, `read_package`, `version_key` (Task 1); `golden/fixture.mp4`, `golden/reference_fixture.json` (Task 3).
- Produces: `python make_release.py --init-key` (creates `~/.ease/release_ed25519.key` mode 0600 if absent, writes `ease_manager/release_pubkey.txt`, prints backup instructions; refuses to overwrite an existing key); `python make_release.py [--out DIR] [--allow-dirty-for-test]` → `DIR/ease-<version>.zip` (default `~/Downloads`), where version = today `YYYY.MM.DD.N` (N = 1 + count of existing tags `release-YYYY.MM.DD.*`), after: clean tree check, `bash run_smoke_test.sh` PASS, `golden_check.py` PASS, then tags `release-<version>`; prints the zip path, size, manifest fingerprint (first 8 hex of SHA-256 of `manifest.json`) and the first-install PowerShell block.
- File selection: `git ls-files` minus the Global Constraints exclusions; payload files base64-encoded; any remaining file with a non-allowed extension → abort listing it.
- Assets: OpenFace entries from `weights.sha256` + HF URL; MediaPipe entry from Global Constraints; ffmpeg: choose the current gyan.dev release-essentials versioned zip URL (not "latest"), download it once, record its SHA-256 and size, `extract: ["bin/ffmpeg.exe", "bin/ffprobe.exe"]`, `platform: "windows"`.
- First-install PowerShell block (printed and added to the guide):
  ```powershell
  $z = Get-ChildItem "$env:USERPROFILE\Downloads\ease-*.zip" | Sort-Object LastWriteTime | Select-Object -Last 1
  Expand-Archive $z.FullName "$env:TEMP\ease-install" -Force
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  & "$env:USERPROFILE\.local\bin\uv.exe" run --python 3.11 --no-project --directory "$env:TEMP\ease-install" -- python -m ease_manager install --package $z.FullName
  ```

- [ ] **Step 1: Write the failing tests** — `test_make_release.py` (temp key via `EASE_RELEASE_KEY` env, `--allow-dirty-for-test`, skip smoke via `EASE_RELEASE_SKIP_TESTS=1` honoured only together with `--allow-dirty-for-test`):
  - built zip passes `read_package` with the test public key; every member extension is allowed; no member under `runs/`, `.venv`, `weights/`, `.claude/`; `golden/fixture.mp4.b64` present and decodes to the repo file byte-identically; manifest has 5 OpenFace assets, 1 MediaPipe, 1 ffmpeg with 64-hex sha256 and positive size; zip < 20 MB.
  - `--init-key` twice → second refuses; key file mode is 0600.
  - a stray `notes.wav` tracked by git (in a temp clone) → abort naming it.
- [ ] **Step 2: Run** `.venv/bin/python test_make_release.py` → FAIL.
- [ ] **Step 3: Implement** `make_release.py`; run `--init-key` for real (Kerun's key) and commit only `release_pubkey.txt`.
- [ ] **Step 4: Run** → `RESULT: PASS ✅`.
- [ ] **Step 5: Commit** `make_release.py ease_manager/release_pubkey.txt RELEASE_NOTES.md release_changes.json test_make_release.py .gitignore`.

### Task 7: App reads its locations and version from the launcher (after the report/UI integration lands)

**Files:**
- Modify: `app.py` (`TMP_DIR` ~:73, `GRADIO_TMP` ~:43, `RUNS_DIR` ~:787, `EXPORTS_DIR` ~:1073, page header, a closed "About this install" accordion), `verify_install.py` (accept `weights` as a link)
- Test: `test_install_env.py`

**Interfaces:**
- Consumes: env vars set by `start` (Task 5).
- Produces: `RUNS_DIR = Path(os.environ["EASE_DATA_DIR"]) / "runs"` when set, else today's path; same for `EXPORTS_DIR` (`exports`); `TMP_DIR`/`GRADIO_TMP` under `EASE_TEMP_DIR` when set; header shows `EASE_VERSION` (or `dev`); About shows version, pipeline epoch, install fingerprint read from `EASE_INSTALL_REPORT` (missing file → "not installed via the manager"). Defaults unchanged when the env vars are absent, so `golden_check.py` and the smoke suite are unaffected.

- [ ] **Step 1: Write the failing test** — `test_install_env.py` (run in `.venv`): import app in a subprocess with the four env vars pointing at a temp dir → `app.RUNS_DIR`, `EXPORTS_DIR`, `TMP_DIR` are under it; a saved run lands in `<data>/runs`; header HTML contains the version; About contains the fingerprint; without the env vars the paths equal today's.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** this test, the full smoke suite and `golden_check.py` → PASS.
- [ ] **Step 5: Commit.**

### Task 8: End-to-end acceptance on the Mac, guide, and docs

**Files:**
- Create: `test_manager_e2e.py`
- Modify: `run_smoke_test.sh` (add the manager tests), `MIGRATION.md`, the colleague guide (`~/Downloads/Guide  (1).docx` → new `Guide - EASE install and updates.docx`, via python-docx in a scratch venv)

- [ ] **Step 1: E2E** — `test_manager_e2e.py` (macOS, real uv, real envs, `EASE_ROOT=<tmp>`): build release A with `make_release.py --allow-dirty-for-test` and a test key, `install` it, `start` (no Edge on Mac → browser fallback disabled via `EASE_NO_BROWSER=1`), request `http://127.0.0.1:<port>` → 200, stop; build release B with one harmless code change (a comment), `update` → passes gate, `state.previous == A`; build release C with a deliberate measurement change NOT declared → refused, state unchanged; `rollback` → current A. Expected: `RESULT: PASS ✅`.
- [ ] **Step 2:** add Tasks 1–5 tests to `run_smoke_test.sh`; full suite PASS.
- [ ] **Step 3:** Windows review pass (no Windows machine available): re-read every Windows code path against PowerShell 5.1 semantics; parse every generated `.cmd` template by eye; list remaining risks for the laptop-1 acceptance install.
- [ ] **Step 4:** Rewrite the colleague guide: (a) first install — Kerun only, the PowerShell block; (b) "Add EASE to my desktop" for each colleague; (c) Start EASE; (d) updating from an email zip; (e) Roll back; (f) troubleshooting (another account has it open; no update found; update refused because a check failed — send Kerun the log). Update MIGRATION.md to point to it.
- [ ] **Step 5: Commit.**

## Execution order
- Wave 1 in parallel: Tasks 1, 2, 3, 4 (independent files; Task 3 touches only `golden_check.py` and new files).
- Wave 2 in parallel: Tasks 5 and 6 (interfaces fixed above).
- Task 7 after the report/UI integration has merged on main.
- Task 8 last. Laptop 1 first install, supervised, is the real Windows acceptance test.
