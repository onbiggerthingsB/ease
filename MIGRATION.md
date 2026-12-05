# Migrating EASE affect-analysis to the MGH computer

This tool analyzes participant clips (face → OpenFace AUs, voice → eGeMAPS) and builds the
pre→post Δ report. To run the trial on an MGH-managed computer you **rebuild the environment
there** — you do **not** copy the 4.4 GB of virtual environments. The code is tiny; the
heavy parts (PyTorch, OpenCV) are reinstalled from pinned lockfiles that are byte-for-byte
verified against the working machine, so the result is reproducible.

> **Assumes full internet access** on the MGH computer (to install Python packages). If that
> turns out not to be true, see **§6 Restricted / no internet**.

---

## ▶ The study laptops: install and update from GitHub (EASE manager)

The three MGH laptops now use the EASE manager (`ease_manager/`), not the hand install below. The
colleague steps — first install, "Add EASE to my desktop", Start / Update / Roll back EASE and
troubleshooting — are in **`Guide - EASE install and updates.docx`** (Kerun's copy is in
`~/Downloads`; it replaces the summer `Guide  (1).docx`). In short:

- **Build and publish (Kerun's Mac):** `python make_release.py --publish` builds a signed,
  text-only `ease-<version>.zip` (MGH email also accepts it) from a clean `main` whose smoke suite
  and golden check pass, tags `release-<version>`, pushes `main` and that tag to the public repo
  https://github.com/onbiggerthingsB/ease, and creates a GitHub release with two identical assets,
  `ease-<version>.zip` and `ease-latest.zip` (so
  `https://github.com/onbiggerthingsB/ease/releases/latest/download/ease-latest.zip` always serves
  the newest one). The repo address lives only in `ease_manager/feed.py`. It prints the package
  fingerprint and the first-install PowerShell block (`FIRST_INSTALL_PS`: one `& { … }` script
  block that stops at the first failing step). The signing key (`~/.ease/release_ed25519.key`)
  never leaves the Mac: the laptops trust a zip only if it verifies against the key pinned in their
  manager, wherever it was downloaded from. The first release that installs
  the manager on the laptops must be built from `release-int` at 382e33d or later, so every
  laptop's manager already checks updates on both clips (an older manager gates an update on
  `fixture.mp4` alone). Before building: a torch / PyTorch upgrade, or anything that changes the
  face engine's thread count (thread variables such as `OMP_NUM_THREADS` in the launch
  environment), moves some values on the moving-brow clip in about the 6th significant digit, and
  the before/after check refuses that unless the release declares those values in
  `release_changes.json`.
- **First install (Kerun, once per laptop):** paste that block into Windows PowerShell; it
  downloads `ease-latest.zip` from GitHub (or, if that fails, uses the newest `ease-20*.zip` saved
  in Downloads), unzips it into a new `%TEMP%\ease-install-<time>` folder and runs the installer. No admin (unless the Microsoft Visual C++ 2015-2022 x64 runtime is
  missing: the install then stops before any download, with the link): EASE goes into
  `C:\ProgramData\EASE` (else `C:\Users\Public\EASE`) for every account, downloads the models and
  ffmpeg (SHA-256 pinned), builds the three environments from the lockfiles, and switches only after
  `verify_install.py` and the golden check pass. Results from the Oct 27 interim copy or a summer
  copy in that account's Desktop / Downloads / Documents are copied into the shared `data\` folder
  (nothing overwritten; old folder left). On site, Kerun can add `--accept-reference-drift` (this
  laptop's reference-clip values differ from the Mac reference beyond the band; the differences are
  recorded in `data\install_reports\<version>.json`) or `--assets-from FOLDER` (hash-checked local
  copies of blocked downloads) to the end of the block's last command line.
- **Each colleague, once:** type `C:\ProgramData\EASE` into File Explorer's address bar (the folder
  is hidden) and double-click `Add EASE to my desktop` → `Start EASE`, `Update EASE`,
  `Roll back EASE` icons (and the same import for their own older copy; one elsewhere can be named
  with `add-shortcuts --import-from FOLDER`).
- **Updates:** whoever is on the laptop double-clicks `Update EASE`. It downloads
  `ease-latest.zip` from GitHub into the profile's EASE temp folder, keeps it (as
  `Downloads\ease-<version>.zip`) only if the signature verifies and it is newer, then searches
  Downloads as before; if GitHub cannot be reached (1 retry, 20 s socket timeout), a zip saved in
  Downloads from the release page or an email still works (`update --offline` / `EASE_OFFLINE=1`
  skip the online look). Managers older than 2026.12.05.1 do not look online: their first update
  to it must be saved in Downloads by hand. The new version is installed beside the current one and used only if
  the install check and the before/after check pass; `Roll back EASE` toggles to the kept previous
  version. Results stay in `data\runs` and `data\exports`, never touched by updates.
- **Before/after check:** the current and the new version both measure `golden/fixture.mp4` and
  `golden/fixture_brow.mp4` (a moving face, so the brow AUs and `tension_au` are non-zero); every
  existing value of both must stay unchanged on that laptop. At first install only `fixture.mp4`
  is held to the Mac reference: the brow clip's values become the laptop's own baseline in its
  install report (their Mac difference is only logged), and the install fingerprint covers both.
  Once a laptop's version came with the brow clip, an update package without it is refused
  (nothing changed), so the check never falls back to `fixture.mp4` alone. Laptops of the same
  model on the same version show the same fingerprint; a laptop with another processor (another
  core count) can differ in about the 6th digit of some values, and so in its fingerprint — that
  is not a fault, since every update compares a laptop with itself.

Everything below is the older hand-install path (the Oct 27 interim bundle, and the development
Mac), kept for reference.

---

## Windows hand install (older path — the Oct 27 interim bundle)

The MGH computer is **Windows** — a fully supported target (all packages have Windows wheels; this
was cross-checked from the dev machine). After copying the bundle to the PC and unzipping it, open
**PowerShell in the `ease-affect-test` folder** and run:

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
```

That first checks the PC (Microsoft Visual C++ 2015-2022 x64 runtime present — it stops with a
download link if not, **before** the ~2 GB download; Windows on ARM64 gets an "untested" warning),
then installs `uv` + Python 3.11 (user-local, **no admin**) — an existing `uv` older than **0.13.4**
is upgraded or the script stops (security floor, §2a) — rebuilds the three venvs from the
lockfiles, checks for ffmpeg, and runs the verification, which includes a SHA-256 check of every
OpenFace weight file (expect 5–15 min — it downloads PyTorch). When it finishes, launch the app:

```powershell
.venv\Scripts\python.exe app.py
```

and open **http://127.0.0.1:7860**.

- **ffmpeg** (only the VOICE channel needs it): `winget install Gyan.FFmpeg` if you have winget/admin,
  otherwise download a static build and add its `bin\` to PATH — see §5. The FACE channel runs without it.
- **Re-check anytime:** `.venv\Scripts\python.exe verify_install.py`

Everything below is reference detail; the two commands above are the whole flow.

---

## 1. What moves, and what does NOT

**Moves (in the bundle):**
- All code: `app.py`, the bridges (`face_bridge.py`, `outcomes_bridge.py`), `voice_features.py`,
  `join_outcomes.py`, `selfreport_scores.py`, `compare_app.py`, the `test_*.py` suite, `static/`.
- The three lockfiles: `requirements-main.lock`, `requirements-face.lock`, `requirements-outcomes.lock`.
  (Other `requirements-*.txt` / `requirements-text.lock` files are **legacy and unused** — only the
  three `.lock` files named here are authoritative.)
- `weights/` — the OpenFace 3.0 model files (~441 MB), materialized as real files so they travel.
- `weights_mp/face_landmarker.task` — the pinned MediaPipe face landmarker (float16 v1, 3.7 MB,
  Apache-2.0) for the exploratory brow-geometry columns (never tallied). If it is ever missing,
  `.venv-face/bin/python face_geometry.py --download` (Windows: `.venv-face\Scripts\python.exe
  face_geometry.py --download`) fetches and SHA-256-checks it.
- `weights.sha256` — the SHA-256 of each of the 5 files in `weights/` and of the model in
  `weights_mp/` (committed; the model files themselves are not in git). `verify_install.py`
  checks every file against it.
- `samples/` — small audio/image fixtures used by `run_smoke_test.sh` / `test_face.py` / `test_voice_sr.py`.
- `assets/oasis/README.md` (the images themselves do **not** travel — see below).
- Setup + verification: `setup.sh`, `setup.ps1`, `verify_install.py`, `run_smoke_test.sh`, this `MIGRATION.md`.

**Does NOT move (rebuilt or intentionally excluded):**
- `.venv/`, `.venv-face/`, `.venv-outcomes/` — **rebuilt on the target** from the lockfiles.
  (`.venv-text/` is dead — a removed channel — and is ignored entirely.) A rollback copy kept on
  the dev machine (`.venv-old-*`, e.g. `.venv-old-2026-10-27`) is **never shipped** either: the
  bundle script skips every `.venv*` folder.
- `runs/`, `_webapp_tmp/`, `_gradio_tmp/`, `_stage_tmp/`, `_exports/`, any `*.mp4/webm/mov/m4a`
  — **participant data / PHI and temp media. Never migrate these.**
- `assets/oasis/*` images **and `docs/oasis_selection.csv`** (the blinding key that maps each image
  to its condition) — license/IRB- and blinding-restricted, handled separately. The **analysis**
  machine doesn't need either; the images are shown to participants on the recording side.
- `.git/`, `.claude/`, `.gstack/` — dev-machine state, not shipped (the bundle is a clean source tree, not a repo).

---

## 2. System prerequisites on the MGH computer

> **Supported targets:** Windows 11 x64 (Intel/AMD), Apple-Silicon Mac (M-series) on **macOS 14
> Sonoma or later**, or modern Linux (Ubuntu 20.04+ / RHEL 8+, i.e. glibc ≥ 2.28).
> - **NOT an Intel Mac** — the pinned PyTorch has no macOS-x86_64 wheel.
> - **NOT macOS 13 or older** — `torch 2.12.0` + `torchvision 0.27.0` (face venv) and `av 17.0.1`
>   (main venv) ship only macOS-14+ wheels (`macosx_14_0_arm64`).
> - **Windows on ARM64 is untested** — the pinned PyTorch/OpenCV builds are x64; `setup.ps1` warns
>   and continues, but expect it may fail.
>
> `setup.sh` / `setup.ps1` and `verify_install.py` detect the unsupported cases and stop early with a
> clear message — before anything large is downloaded. If the MGH machine is an old Linux
> (glibc < 2.28), the face venv won't build — tell me and I'll re-pin.

These must exist on the target. Everything else is handled by `uv` (user-local, no admin).

| Need | Why | If you have admin | If you do NOT have admin |
|------|-----|-------------------|--------------------------|
| **Python 3.11** | runtime for all three venvs | installed automatically by `uv` (`uv python install 3.11`) — no admin needed either way | same — `uv` installs a user-local 3.11 |
| **`uv` ≥ 0.13.4** | builds the venvs; older versions have a critical CA-trust flaw (§2a) | installed / upgraded automatically by setup (standalone installer) | same — the standalone installer is user-local |
| **ffmpeg + ffprobe** | extract 16 kHz audio for the VOICE channel | `brew install ffmpeg` (mac) / `winget install Gyan.FFmpeg` (Win) / `apt-get install ffmpeg` (Linux) | download a **static build**, unzip, add its folder to PATH (no install). See §5. |
| **Microsoft Visual C++ 2015-2022 Redistributable (x64)** — *Windows only* | PyTorch's DLLs need `msvcp140.dll` / `vcruntime140.dll`; without it `import torch` fails ("DLL load failed") | https://aka.ms/vs/17/release/vc_redist.x64.exe or `winget install Microsoft.VCRedist.2015+.x64` | ask IT — it's a system install. Most Windows PCs already have it; `setup.ps1` checks first. |

> The **FACE** channel works without ffmpeg; only the **VOICE** channel needs it. If ffmpeg is
> missing, the app still runs and gates voice to `n/a`.

**If MGH IT must approve software,** hand them this list: *Python 3.11, ffmpeg (LGPL/GPL,
command-line media tool), the `uv` Python installer ≥ 0.13.4 (https://astral.sh/uv), and (Windows)
the Microsoft Visual C++ 2015-2022 x64 Redistributable — the first three run in user space; none
adds system services or inbound network.*

### 2a. `uv` version floor (security) — 0.13.4 or newer

[GHSA-hq85-5cpj-mr62](https://github.com/advisories/GHSA-hq85-5cpj-mr62) (critical, 2026-10-20):
`uv` < 0.13.4 ships a bundled CA store that still trusts an emSign root whose intermediate-CA keys
are compromised, so a network attacker could impersonate PyPI / python.org while `uv` downloads
the Python stack. Both setup scripts therefore **require `uv` ≥ 0.13.4**:

- **`uv` missing** → installed with the standalone installer (latest release), then re-checked.
- **`uv` older, installed by the standalone installer** (the usual case) → `uv self update`, then re-checked.
- **`uv` older, installed by a package manager** → setup prints the exact command and **stops**;
  run it, then re-run setup. Typical commands: `brew upgrade uv` · `pipx upgrade uv` ·
  `<python> -m pip install --upgrade "uv>=0.13.4"` · `conda update -p <env> uv` ·
  `winget upgrade --id astral-sh.uv -e` · `scoop update uv` · `choco upgrade uv`.
- If `uv self update` itself fails (offline, GitHub rate limit) setup stops and says so.

Check by hand any time: `uv --version`. The flaw is in how `uv` *downloads* (TLS trust), so it
matters for every install from now on; venvs built earlier with an older `uv` are only at risk if
one of those downloads was intercepted (the lockfiles pin versions, not hashes). The lockfiles'
`certifi` (Python's CA bundle, used by `requests`) was also bumped to `2026.10.23` in the same round.

---

## 3. Setup (the normal path — full internet)

1. Copy the bundle to the MGH computer and unpack it (`tar -xzf ease-affect-migration.tar.gz`
   on mac/Linux, or use the built-in extractor on Windows). You'll get an `ease-affect-test/` folder.
2. Open a terminal **in that folder** and run the setup for your OS:

   **macOS / Linux**
   ```bash
   bash setup.sh
   ```

   **Windows (PowerShell)**
   ```powershell
   powershell -ExecutionPolicy Bypass -File setup.ps1
   ```

   This first runs the platform checks (Intel Mac / macOS < 14 → stop; Windows: VC++ x64 runtime
   missing → stop, ARM64 → warning) **before** anything large is downloaded, then installs or
   upgrades `uv` to ≥ 0.13.4 (§2a), installs Python 3.11, rebuilds the three venvs from the
   lockfiles, checks for ffmpeg, and runs the verification. Expect **5–15 minutes** (it downloads
   PyTorch etc.).

3. Confirm you see `RESULT: PASS — environment is ready`. If not, read the `FAIL` lines and §5.
   The verification covers: supported platform, the three venvs' key imports, ffmpeg/ffprobe, and
   the **SHA-256 of all 5 files in `weights/` and of `weights_mp/face_landmarker.task`** against
   the committed `weights.sha256`.

---

## 4. Run the trial app

**macOS / Linux**
```bash
.venv/bin/python app.py
```
**Windows**
```powershell
.venv\Scripts\python.exe app.py
```
Then open **http://127.0.0.1:7860**. The app binds to localhost only (no network exposure).

Full regression (optional, macOS/Linux): `bash run_smoke_test.sh`.
Cross-platform check any time: `.venv/bin/python verify_install.py` (Windows: `.venv\Scripts\python.exe verify_install.py`).

---

## 5. Troubleshooting

- **`verify_install.py` says the FACE or VOICE sub-venv is missing** — that venv didn't build.
  Re-run setup; if one lockfile fails to resolve on this OS, see the note in §7.
- **ffmpeg not found (voice gated to n/a)** — install it (§2) or, with no admin, grab a static
  build: macOS/Linux → https://johnvansickle.com/ffmpeg/ or `https://evermeet.cx/ffmpeg/`;
  Windows → https://www.gyan.dev/ffmpeg/builds/. Unzip, then add the folder containing
  `ffmpeg`/`ffprobe` to PATH for the session:
  - macOS/Linux: `export PATH="/full/path/to/ffmpeg/bin:$PATH"`
  - Windows (PowerShell): `$env:Path = "C:\full\path\to\ffmpeg\bin;$env:Path"`
- **`uv` not found after install** — open a new terminal (the installer adds it to PATH) and re-run.
- **`uv X at … is older than 0.13.4`** — setup either ran `uv self update` (standalone install) or
  printed the exact upgrade command for the package manager that installed it. Run that command,
  check `uv --version` ≥ 0.13.4, and re-run setup. See §2a.
- **`Microsoft Visual C++ 2015-2022 Redistributable (x64) NOT found`** (Windows) — install
  https://aka.ms/vs/17/release/vc_redist.x64.exe (admin; or `winget install Microsoft.VCRedist.2015+.x64`,
  or ask IT), then re-run `setup.ps1`. Nothing large was downloaded yet.
- **`macOS 13.x detected …`** — the pinned PyTorch needs macOS 14 Sonoma or later. Update macOS, or
  run the trial on the Windows PC.
- **`Windows on ARM64 detected - this target is UNTESTED`** — only a warning; if the venv build then
  fails, use a Windows x64 (Intel/AMD) PC.
- **MediaPipe model** — `weights_mp/face_landmarker.task` is hash-checked the same way; a mismatch
  or a missing file only affects the exploratory brow-geometry columns (the face_* AU values never
  depend on it), but fix it before analyzing: re-copy `weights_mp/` or run
  `face_geometry.py --download` in `.venv-face`.
- **OpenFace weights** — they ship in `weights/` (~441 MB). `verify_install.py` hashes all 5 files
  against `weights.sha256`; those hashes equal the Hugging Face LFS ids of
  `nutPace/openface_weights` @ rev `3844412b54706ed0a930b99589508ed3c101f39e`. A line
  `SHA-256 MISMATCH` or `MISSING` means a corrupt / partial copy or a different model version —
  **re-copy `weights/` from the bundle and do not analyze participants until it passes** (a
  different model would silently shift every face marker, and past participants can't be re-run).
  Check by hand from the project folder: `shasum -a 256 -c weights.sha256` (macOS),
  `sha256sum -c weights.sha256` (Linux), or in PowerShell
  `Get-FileHash weights\MTL_backbone.pth -Algorithm SHA256` and compare with the file. If the weights
  are absent, OpenFace will try to download them from Hugging Face (`nutPace/openface_weights`) on
  first face analysis, which needs internet to that host — and the result must still pass the hash check.

---

## 6. Restricted / no internet (only if §2's "full internet" is wrong)

The lockfiles are plain version pins, so an **offline install works** — but the wheels you carry must
be downloaded on a machine of the **SAME OS + CPU architecture** as the MGH computer (PyTorch/OpenCV
wheels are platform-specific). `uv` itself must also be available offline (carry its binary or have
IT install it) — and it must be **≥ 0.13.4** (§2a), on both the downloading and the MGH machine.

**(a) On a same-platform machine WITH internet — download every wheel:**
```bash
uv pip download -r requirements-main.lock      -d wheels-main
uv pip download -r requirements-face.lock      -d wheels-face
uv pip download -r requirements-outcomes.lock  -d wheels-outcomes
```
Carry the three `wheels-*` folders with the bundle, plus a **static ffmpeg** binary (§5).

**(b) On the MGH machine (offline) — create each venv, then install from the local wheels:**

macOS / Linux:
```bash
uv python install 3.11        # once; works offline if uv already cached a 3.11, else carry it too
for p in main:.venv face:.venv-face outcomes:.venv-outcomes; do
  lock="${p%%:*}"; venv="${p##*:}"
  uv venv "$venv" --python 3.11
  uv pip install --no-index --find-links "wheels-$lock" -r "requirements-$lock.lock" --python "$venv/bin/python"
done
.venv/bin/python verify_install.py
```
Windows (PowerShell):
```powershell
uv venv .venv          --python 3.11; uv pip install --no-index --find-links wheels-main     -r requirements-main.lock     --python .venv\Scripts\python.exe
uv venv .venv-face     --python 3.11; uv pip install --no-index --find-links wheels-face     -r requirements-face.lock     --python .venv-face\Scripts\python.exe
uv venv .venv-outcomes --python 3.11; uv pip install --no-index --find-links wheels-outcomes -r requirements-outcomes.lock --python .venv-outcomes\Scripts\python.exe
.venv\Scripts\python.exe verify_install.py
```
If any of this is unclear, send me the exact OS/arch and I'll hand you a ready-to-run offline bundle.

---

## 7. Notes for whoever rebuilds it

- **Reproducibility is guaranteed by the lockfiles**, which were verified byte-exact against the
  working machine (Python 3.11.15). Key pins: `gradio==6.15.2`, `torch==2.4.1` (main) / `2.12.0`
  (face), `opensmile==2.6.0`, `numpy==1.23.5` (main) / `1.26.4` (face & outcomes).
  One deliberate deviation since that check: `certifi` 2026.5.20 → **2026.10.23** in all three
  lockfiles (CA bundle only — no measurement code; the dev machine's existing venvs keep 2026.5.20
  until they are rebuilt). The bumped lockfiles still resolve for Windows x64 and macOS 14 arm64.
- **Model weights are pinned by hash**: `weights.sha256` (see §5) — the same idea as the lockfiles,
  for the ~441 MB that isn't installed from PyPI.
- The three venvs are **deliberately separate** (incompatible numpy/torch pins) and talk via
  subprocess bridges — keep them separate; do not merge.
- The app discovers each sub-venv's interpreter cross-platform (`bin/python` on macOS/Linux,
  `Scripts\python.exe` on Windows), so no path edits are needed per OS.
- If a single pinned version has no wheel for the target OS, install that one package without the
  pin (`uv pip install <name>`), then re-run — but note the deviation in the study record.
- **PHI hygiene on the new machine:** raw uploaded clips are deleted after every analysis and at
  launch/reset; only de-identified JSON/CSV persist under `runs/`. The "Download data (CSV)" export
  is de-identified. Do not copy `runs/` or any clip back off the MGH machine except per your IRB plan.
