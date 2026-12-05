# EASE — install once by email, update by email, shared by every profile on a laptop

Status: design, 2026-10-27. Decided with Kerun in chat; Claude's own calls are marked **(Claude's call)**.

## Intent and why
EASE (the local face/voice affect-marker app) has to run on **three MGH Windows laptops**. In the
summer it was installed by hand: a big zip, PowerShell commands typed from a guide, ffmpeg copied in
manually, and updates as a code zip that colleagues dragged over the install folder. That broke in
predictable ways: MGH email blocked the zip until scripts and binaries were stripped; a code-only
zip cannot add or upgrade Python packages; colleagues hit port-in-use and wrong-folder errors.

Kerun wants it to behave like installed software:
- **First install:** Kerun emails the package to themselves, signs into their own MGH email on each
  laptop, downloads it, and installs it once.
- **Everyone on the laptop can use it:** colleagues sign into the laptop with their own Windows
  profiles; the app is available to all of them, not just the profile that installed it.
- **Updates by email:** Kerun emails a zip to whoever is using a laptop; that person downloads it
  and opens it, and the laptop is updated — for every profile on it.
- **Results:** one shared results folder per laptop (decided by Kerun).

Success = a colleague with no technical background can apply an update in under five minutes, the
three laptops provably produce identical numbers, and nothing a participant contributed is ever
lost or exposed by an install or update.

## Goals
1. A first-install package small enough to email and **text-only**, so MGH email accepts it.
2. One-time install per laptop, no admin rights, into a folder every Windows profile can use.
3. Desktop icons: **Start EASE** (opens the app in its own window), **Update EASE**, **Roll back
   EASE**; each colleague can add them to their own desktop with one click.
4. Updates arrive as an emailed zip; the updater verifies it came from Kerun, installs it beside the
   current version, rebuilds only what changed, runs the install check and the before/after
   (golden) check, and switches only if both pass — otherwise it stays on the old version and says why.
5. One shared results folder per laptop, outside the program folder, never touched by updates.
6. Every result records the app version and environment; the app header shows the version.
7. An updated colleague guide (Windows) for start / update / roll back / troubleshoot.

## Non-goals
- A central server that other machines reach over the network (clips would cross the network to a
  machine with no login — needs IT security approval).
- Git on the laptops, a hosted code repository, or app-store-style auto-updates.
- An installer .exe / MSI, code signing for Windows SmartScreen, or anything needing admin.
- Mac installs for colleagues (Kerun's Mac stays the development and release-building machine).
- Changing what EASE measures (the measurement pipeline is frozen by the other work streams).

## Anti-goals (would be a failure even if it "works")
- An update that silently changes measurement numbers, or leaves a laptop half-updated.
- A laptop that installs a zip someone other than Kerun made (email is a phishing channel).
- Results lost, overwritten, or stranded in one profile after an update.
- Participant media or identifiers in any package, log, or results file.
- Colleagues needing to type commands or edit files to update.

## Constraints (facts)
- MGH email: attachments ~25 MB max; zips containing scripts (.ps1/.sh) or binaries were blocked in
  the summer. Plain text (.py, .md, .txt, .lock, .json, .css) went through.
- Laptops have internet (summer). Admin rights unknown → design must not need them.
- Full install footprint is several GB (three Python 3.11 environments incl. torch) plus ~445 MB of
  models and ffmpeg — far beyond email, so these are downloaded on the laptop from official sources
  and checked against pinned SHA-256 hashes (OpenFace weights at the pinned Hugging Face revision,
  MediaPipe face_landmarker.task float16 v1, a pinned ffmpeg build).
- uv ≥ 0.13.4 (security advisory GHSA-hq85-5cpj-mr62); lockfiles already pin every package.
- Raw clips are deleted after analysis, so a measurement drift after an update can never be undone:
  the golden check must gate every switch.
- OpenFace 3.0 and openSMILE are non-commercial research licences (internal research use; no
  third-party access) — packages are for the study team only.

## How it works (decided)
### Package (built on Kerun's Mac)
- One command builds `ease-<version>.zip` only from a clean, tagged commit whose smoke suite and
  golden check pass. Version = date-based (e.g. 2026.10.27) plus short commit id.
- **Text-only (Claude's call on mechanism):** the zip contains only code and text. Anything binary
  that must ship (the tiny test fixtures used by the golden check) is carried as base64 text and
  restored on install. Windows launcher scripts are not shipped as scripts; the installed manager
  writes them.
- **Signed (Claude's call):** a manifest inside the zip lists every file's SHA-256 and is signed
  with an Ed25519 key that stays on Kerun's Mac; the matching public key is installed on each laptop
  at first install. Unsigned or tampered zips are refused. Kerun must back up the private key
  (losing it means a fresh first install to rotate keys).

### First install (Kerun, once per laptop)
- Kerun downloads the zip from email, extracts it, and pastes one short block of PowerShell from the
  guide (no script file needed): it installs uv into the shared folder and runs the package's
  Python installer.
- Installs into **`C:\ProgramData\EASE`** (Claude's call), created without admin; the installer
  grants the local Users group modify rights on that folder so every profile can run and update it.
  Python, uv and uv's cache live inside that folder too, so other profiles never depend on the
  installing user's profile. If the laptop's policy forbids this, the installer says so plainly and
  offers a per-user install as a fallback.
- Layout (Claude's call): `versions\<version>\` (code + its three environments), a pointer to the
  current version, `shared\` (models, ffmpeg, uv, Python), `data\` (shared results and exports),
  `logs\`.
- Downloads models and ffmpeg, verifies hashes, builds the environments from the lockfiles, runs
  the install check and the golden check, and creates the icons for the installing profile.

### Every colleague (once)
- Opens `C:\ProgramData\EASE` and double-clicks **"Add EASE to my desktop"** — creates the three
  icons in their own profile. No admin.

### Start EASE
- Stops any earlier EASE still holding the port (the summer port-in-use crash), starts the current
  version with the shared results folder, and opens it in an app-style window (Edge app mode)
  **(Claude's call)**. Shows the version in the header.

### Update EASE
- Finds the newest EASE update zip in the user's Downloads (or lets them pick one), verifies the
  signature and file hashes, refuses downgrades, and refuses to run while EASE is open on that
  laptop under any profile.
- Installs the new version beside the current one, rebuilds only environments whose lockfile
  changed, downloads only models whose hash changed, runs the install check and the golden check
  (synthetic reference; cross-machine tolerance as already defined in golden_check.py), then
  switches the pointer. On any failure it keeps the old version and shows a plain message plus the
  log location.
- Keeps the previous version for **Roll back EASE** (one click, switches the pointer back).

### Data
- Shared results folder per laptop: `C:\ProgramData\EASE\data` (runs JSON + CSV exports),
  de-identified numbers only. The app reads its data location from the launcher, so updates and
  roll-backs never move or overwrite results. First install migrates any summer-era `runs/` found
  on the laptop into it.

## Settled after the builder check (Claude's calls unless marked)
- **What the before/after (golden) check compares on a laptop.** Every package carries the exact
  reference clip bytes (as base64 text), so every machine analyses identical input instead of
  re-encoding a fixture with its own ffmpeg. First install: compare against the Mac reference with
  golden_check.py's cross-machine tolerance, then record the laptop's own reference. Updates: run
  the current and the new version side by side on the same laptop on that clip; every existing value
  must match exactly, new values are allowed. A release that deliberately changes an existing value
  must declare it in the signed manifest (which keys, why, and a new pipeline epoch); the updater
  shows the declaration and records it in provenance. Cross-laptop proof: each install/update writes
  an install report with a fingerprint of the reference outputs, shown in the app's About panel —
  the three laptops should show the same fingerprint.
- **If `C:\ProgramData\EASE` is blocked:** try `C:\Users\Public\EASE` (already writable by every
  profile). If both fail, stop with a plain message; a per-profile install exists only as an explicit
  opt-in, because it loses shared results and one-update-for-everyone. No silent fallback.
- **Summer installs.** The installer and "Add EASE to my desktop" look for a summer copy in the
  current profile (Desktop, Downloads, Documents), import its `runs/` and `_exports/` into the shared
  results folder without overwriting anything, and rename its old shortcut to "EASE (old summer
  version — don't use)". Old folders are left in place.
- **Which code ships first.** The first package is built only after the current improvement work is
  merged and verified (Kerun: install "after everything's done"). The installer work may then change
  app.py's results / exports / temp locations and the header version display.
- **Who gets access (decided by Kerun):** the three laptops are used only by the study team, so
  every profile on a laptop (the local Users group) can run, update and read the shared results.
  If anyone outside the team ever gains sign-in access, switch to named accounts before they do.
- **"Under five minutes"** means a colleague's hands-on time. Updates that change large packages
  (e.g. torch) can take longer end-to-end; the updater shows progress and an estimate.

## Left to the builder
- Exact signing library (e.g. Python `cryptography`, or OpenSSH `ssh-keygen -Y verify`, which ships
  with Windows), as long as no admin and no extra install step is needed.
- How the "is EASE running under another profile" check works.
- Edge app-mode details (dedicated browser profile so closing the window can stop the server).
- Log format, retention of old versions beyond one rollback, progress messages.
- Mac-side release command name and output folder.
- Updating the colleague Guide (`~/Downloads/Guide  (1).docx`) to the new flow.
