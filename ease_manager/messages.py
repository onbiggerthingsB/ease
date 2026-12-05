"""Every sentence the EASE manager shows a person, plus the launcher (.cmd) template.

Plain language, no jargon, no stack traces. Plain ASCII only, so the text reads the same in any
Windows console code page. Placeholders use str.format names.
"""

from .feed import RELEASES_PAGE_SHOWN as _PAGE   # github.com/onbiggerthingsB/ease/releases

# ── general ───────────────────────────────────────────────────────────────────────────────────
NOTHING_CHANGED = "Nothing was changed."
STAYS_ON = "Nothing was changed: EASE stays on version {current}."
NOT_INSTALLED_YET = "EASE was not installed. Running the same install again continues where it stopped."
LOG_HINT = "Details were saved in {log}"
SEND_LOG = "Please tell Kerun and send this file: {log}"
TELL_KERUN = "Please tell Kerun."
STEP_FAILED = "{reason} {outcome} {send}"
FILE_ERROR = "EASE could not write its files ({why})."
PACKAGE_INVALID = ("{name} is not a valid EASE package ({what}), so it was not used. "
                   "Nothing was changed. Please tell Kerun.")
UNEXPECTED = "Something unexpected went wrong. {outcome} {send}"
INTERRUPTED = "Stopped before finishing. {outcome}"
NOT_INSTALLED = ("EASE is not installed on this laptop yet. Kerun installs it once per laptop "
                 "(see the EASE guide).")
STATE_DAMAGED = "EASE's settings file on this laptop is damaged. Nothing was changed. {send}"
BUSY = ("EASE is being installed or updated right now (in another window or another account on this "
        "laptop). Wait until that has finished, then try again. Nothing was changed.")
OPEN_ELSEWHERE = ("EASE is open in another account on this laptop (or still open in this one). "
                  "Close EASE in every account, or restart the laptop, then try again. "
                  "Nothing was changed.")
START_OTHER_ACCOUNT = ("EASE is open in another account on this laptop (or another program is using "
                       "its connection, port {port}). Only one account can use EASE at a time: ask "
                       "them to close it, or restart the laptop, then try again.")
OLD_COPY_OPEN = ("Another program in this account is using EASE's connection (port {port}) - most "
                 "likely an older EASE copy, for example one started from Downloads. Close its window, "
                 "then try again. Nothing was changed.")
LOW_DISK = ("EASE needs at least {need} GB of free disk space for this {what}, but this drive has only "
            "{free} GB free. Free up some space (for example empty the Recycle Bin or delete old "
            "downloads), then try again. Nothing was changed.")
WHAT_INSTALL = "first install"
WHAT_UPDATE = "update"

# ── install ───────────────────────────────────────────────────────────────────────────────────
INSTALL_BEGIN = "Installing EASE {version} into {root}"
PACKAGE_FINGERPRINT = ("Package fingerprint: {fingerprint}   (Kerun: check that it matches the "
                       "fingerprint shown when this package was built.)")
ALREADY_INSTALLED_SAME = "EASE {version} is already installed in {root}."
ALREADY_INSTALLED_OTHER = ("EASE is already installed in {root} (version {current}). To change "
                           "versions, use \"Update EASE\" instead. Nothing was changed.")
UV_MISSING = ("The uv tool could not be found, so EASE was not installed. Please follow the "
              "first-install steps in the EASE guide again.")
UV_TOO_OLD = ("The uv tool on this laptop is too old (version {found}; EASE needs {need} or newer). "
              "Please follow the first-install steps in the EASE guide again: they download the "
              "latest uv. Nothing was changed.")
UV_BROKEN = "The uv tool on this laptop did not run, so EASE was not installed. {send}"
PYTHON_FAILED = ("EASE could not install Python 3.11 into {where}. Check the internet connection and "
                 "try again. {send}")
VCREDIST_MISSING = ("This laptop does not have the Microsoft Visual C++ 2015-2022 Redistributable (x64), "
                    "which EASE's face analysis (PyTorch) needs. Install it from "
                    "https://aka.ms/vs/17/release/vc_redist.x64.exe (it needs an administrator - or ask "
                    "MGH IT), then run the install again. Nothing was changed.")
ROOT_NOT_ASCII = ("EASE cannot be installed for this account only: its folder {root} has letters "
                  "outside A-Z (in the Windows account name), which EASE's voice analysis cannot "
                  "handle. Install it for the whole laptop instead (without --per-user). Nothing was "
                  "changed.")
LONG_ROOT = ("Note: this account's EASE folder path is long ({n} characters), so some of EASE's files "
             "come close to Windows' 260-character path limit. If the install fails, tell Kerun.")
FIRST_INSTALL_GATE = ("This laptop's measurements of the reference clip do not match Kerun's "
                      "reference ({keys}), so EASE was not installed. Kerun: the numbers are listed "
                      "above and in the log. If they are only small differences between computers, run "
                      "the same install command again with --accept-reference-drift added at the end "
                      "(the differences are then recorded in the install report). {send}")
FIRST_INSTALL_MISSING = ("This laptop's measurement of the reference clip did not produce some values "
                         "Kerun's reference has ({keys}), so EASE was not installed. {send}")
DRIFT_HEAD = "{count} value(s) differ from Kerun's reference by more than the allowed amount:"
DRIFT_LINE = "  {key}: reference {ref}, this laptop {new} (difference {diff})"
DRIFT_MORE = "  ... and {count} more (all of them are in the log)"
DRIFT_ACCEPTED = ("Kerun accepted these {count} difference(s) (--accept-reference-drift); they are "
                  "recorded in this laptop's install report.")
INSTALLED = "EASE {version} is installed in {root}."
INSTALL_FINGERPRINT = ("Install fingerprint: {fingerprint} (EASE laptops of the same model on the same "
                       "version should show the same fingerprint; a different processor can change it).")
ADD_ICONS_HINT = ("Colleagues: type {root} into the File Explorer address bar and press Enter "
                  "(C:\\ProgramData is a hidden folder, so browsing to it may not work), then double-click "
                  "\"Add EASE to my desktop\" once, to get the EASE icons on your own desktop.")
PER_USER_NOTE = ("This is a per-account install: only this Windows account can use it, and results "
                 "are not shared with other accounts.")
ASSETS_FROM_MISSING = "The folder {folder} (--assets-from) does not exist. Nothing was changed."

# ── steps (progress) ──────────────────────────────────────────────────────────────────────────
STEP_CHECK_PACKAGE = "Checking the package ..."
STEP_PYTHON = "Setting up Python 3.11 (first time only) ..."
STEP_UNPACK = "Unpacking EASE {version} ..."
STEP_ENVS = "Preparing EASE's Python environments (this can take several minutes the first time) ..."
STEP_ENV_ONE = "  - building the '{name}' environment ..."
STEP_ASSETS = "Downloading and checking the models and tools ..."
STEP_ASSET_ONE = "  - {name}: {pct}%"
STEP_ASSET_LOCAL = "  - {name}: copied from {folder} (checked)"
STEP_VERIFY = "Running the install check ..."
STEP_MEASURE_OLD = "Before/after check: measuring the reference clip with the current version {version} ..."
STEP_MEASURE_NEW = "Before/after check: measuring the reference clip with version {version} ..."
STEP_MEASURE_FIRST = "Checking this laptop's measurements against Kerun's reference ..."
STEP_MEASURE_BROW = "  - and the second reference clip (a moving face) ..."
# first install: the moving-face clip is NOT held to Kerun's reference (its difference is only
# logged); its values become this laptop's own baseline for later updates
STEP_MEASURE_BROW_FIRST = "  - and recording this laptop's own values on a second clip (a moving face) ..."
STEP_SWITCH = "Switching to EASE {version} ..."

# ── update ────────────────────────────────────────────────────────────────────────────────────
# "Update EASE" first looks on the EASE GitHub page, then in Downloads (an emailed zip still works)
ONLINE_CHECKING = "Looking for a new EASE version on the EASE GitHub page (" + _PAGE + ") ..."
ONLINE_DOWNLOADED = ("Downloaded EASE update {version} from the EASE GitHub page; it is in your Downloads "
                     "folder as {name}.")
ONLINE_FAILED = ("EASE could not check its GitHub page for an update just now, so it looks in your "
                 "Downloads folder instead.")
UP_TO_DATE = ("EASE on this laptop is up to date (version {current}): the EASE GitHub page has no newer "
              "version. If Kerun sent you a newer update by email, save the zip into your Downloads "
              "folder, then open \"Update EASE\" again. Nothing was changed.")
NO_UPDATE_FOUND = ("No EASE update found in Downloads ({folder}). Download the newest ease-<version>.zip "
                   "from the EASE GitHub page (" + _PAGE + "), or save the zip from Kerun's email, into "
                   "your Downloads folder, then open \"Update EASE\" again. Nothing was changed.")
NO_UPDATE_PICKED = "No update file was chosen. Nothing was changed."
PICK_TITLE = "Choose the EASE update (.zip) from the EASE GitHub page or an email"
PICK_FILETYPE = "EASE update"
UPDATE_FOUND = "Found EASE update {version} ({name})."
UPDATE_DROPS_BROW = ("EASE update {version} leaves out the second reference clip (a moving face) that "
                     "version {current} on this laptop came with, so its before/after check would be "
                     "weaker. It was not installed. Nothing was changed. Please tell Kerun.")
NOT_NEWER_DOWNLOADS = ("The newest EASE update in Downloads is version {found}, but this laptop "
                       "already has version {current}. Nothing was changed.")
NOT_NEWER_PACKAGE = ("{name} is EASE version {found}, which is not newer than the version on this "
                     "laptop ({current}). Nothing was changed.")
ROLLED_BACK_FROM = ("The newest EASE update found is version {found}, but this laptop was rolled back "
                    "from {found} to {current} with \"Roll back EASE\", so it was not installed again. "
                    "To go back to {found}, double-click \"Roll back EASE\". Nothing was changed.")
UV_TOO_OLD_UPDATE = ("This update needs the uv tool version {need} or newer, but EASE's copy of uv on "
                     "this laptop is version {found}. Nothing was changed. Please tell Kerun.")
UV_BROKEN_UPDATE = "EASE's copy of the uv tool on this laptop did not run. Nothing was changed. {send}"
KEY_MISSING = ("The EASE release key on this laptop is missing or damaged, so updates cannot be "
               "checked. Nothing was changed. {send}")
UPDATE_BEGIN = ("Updating EASE {current} to {version}. Version {current} stays in place until the new "
                "version has passed all its checks.")
RELEASE_NOTES = "What's new in {version}:"
VERIFY_FAILED = "The install check found a problem with EASE {version}. {outcome} {send}"
GATE_CHANGED = ("The before/after check found that EASE {version} would change existing "
                "measurements ({keys}). {outcome} {send}")
GATE_MISSING = ("The before/after check found that EASE {version} no longer produces some existing "
                "measurements ({keys}). {outcome} {send}")
DECLARED = "This update deliberately changes these measurements, as Kerun declared: {items}"
UPDATED = ("EASE was updated to version {version}. Version {previous} is kept: \"Roll back EASE\" "
           "returns to it.")

# ── rollback ──────────────────────────────────────────────────────────────────────────────────
NO_PREVIOUS = "There is no earlier EASE version on this laptop to go back to. Nothing was changed."
PREVIOUS_MISSING = ("The earlier EASE version {previous} is no longer on this laptop, so EASE cannot "
                    "go back to it. Nothing was changed.")
PREVIOUS_FILES_UNKNOWN = ("EASE cannot tell which models and tools version {previous} was checked with, "
                          "so it did not go back to it. Nothing was changed. {send}")
STEP_ROLLBACK_FILES = "Putting back the models and tools EASE {version} was checked with ..."
ROLLED_BACK = ("EASE is now on version {current}. Version {previous} is kept: \"Roll back EASE\" again "
               "returns to it.")

# ── start ─────────────────────────────────────────────────────────────────────────────────────
STARTING = "Starting EASE {version} ... (this can take a minute)"
START_STOPPED_OLD = "An earlier EASE that was still running in this account was stopped first."
START_OLD_COPY = ("Another program in this account is using EASE's connection (port {port}) - most "
                  "likely an older EASE copy, for example one started from Downloads. Close its window, "
                  "then start EASE again.")
START_STILL_ANALYSING = ("EASE is still finishing an analysis in this account (its result is being "
                         "saved). Wait a minute or two until it has finished, then start EASE again.")
START_FAILED = ("EASE did not start. Close this window and try again; if it happens again, tell "
                "Kerun and send this file: {log}")
START_SLOW = ("EASE did not start within {seconds} seconds. Close this window and try again; if it "
              "happens again, tell Kerun and send this file: {log}")
VERSION_MISSING = ("The installed EASE version {version} is incomplete on this laptop. "
                   "Please tell Kerun.")
OPEN_IN_BROWSER = "EASE is open in your web browser at {url}"
WINDOW_OPEN = ("EASE is open in its own window. Keep this window open while you use EASE (it can stay "
               "minimised on the taskbar); closing EASE's window stops EASE.")
KEEP_OPEN = "Keep this window open while you use EASE."
CLOSE_TO_STOP = "Close this window to stop EASE."
RUNNING_NO_BROWSER = "EASE is running at {url} . Close this window to stop EASE."
FINISHING = ("EASE is finishing an analysis and will stop when it is done (the result is saved and the "
             "clip deleted). Please keep this window open.")
STOPPED = "EASE has stopped."

# ── shortcuts / summer copies / status ────────────────────────────────────────────────────────
SHORTCUTS_DONE = "Added \"Start EASE\", \"Update EASE\" and \"Roll back EASE\" to your desktop."
SHORTCUTS_FAILED = ("EASE could not add its icons to your desktop ({reason}). You can still start "
                    "EASE by double-clicking \"Start EASE\" in {root}.")
SUMMER_IMPORTED = ("Copied {copied} result file(s) from an old summer copy of EASE into the shared "
                   "results folder ({skipped} were already there, {renamed} saved under a "
                   "'(summer)' name). The old folder was left in place.")
SUMMER_FROM = "  from the old copy in {folder}"
SUMMER_DEFERRED = ("{count} result file(s) in an old summer copy may still be being written (or could not "
                   "be read yet), so they were left for next time: close the old EASE, then double-click "
                   "\"Add EASE to my desktop\" again later.")
IMPORT_FROM_INVALID = ("{folder} has no runs or _exports folder, so it is not an old EASE copy with "
                       "results. Nothing was changed.")
SUMMER_FAILED = ("EASE could not copy the results from the old summer copy in {folder}. "
                 "Nothing there was changed or deleted. {send}")
SUMMER_RETIRED = ("Renamed {count} old summer EASE icon(s) on your desktop to \"EASE (old summer "
                  "version - don't use)\".")
STATUS_VERSION = "EASE version:          {version}"
STATUS_PREVIOUS = "Previous version:      {previous}"
STATUS_FINGERPRINT = "Install fingerprint:   {fingerprint}"
STATUS_ROOT = "Installed in:          {root}"
STATUS_DATA = "Shared results folder: {data}"
STATUS_NONE = "none"
STATUS_NO_FINGERPRINT = "not recorded"

# ── command-line help ─────────────────────────────────────────────────────────────────────────
HELP_DESCRIPTION = "Install, update, roll back and start EASE on this laptop."
HELP_INSTALL = "first install from a package zip (Kerun, once per laptop)"
HELP_PACKAGE_INSTALL = "the EASE package zip"
HELP_PER_USER = "install for this Windows account only (results are then not shared)"
HELP_ASSETS_FROM = ("a folder holding copies of the models / ffmpeg zip (checked against the "
                    "package's SHA-256 before use); anything not found there is downloaded")
HELP_ACCEPT_DRIFT = ("Kerun only: install even if this laptop's reference-clip values differ from "
                     "Kerun's reference by more than the allowed amount (they are recorded)")
HELP_UPDATE = ("apply the newest signed EASE update: downloaded from the EASE GitHub page, or found "
               "in Downloads")
HELP_PACKAGE_UPDATE = "use this update zip instead of looking online and in Downloads"
HELP_OFFLINE = "do not look on the EASE GitHub page; only search Downloads (the same as EASE_OFFLINE=1)"
HELP_PICK = "if no update is found online or in Downloads, let me choose the file"
HELP_ROLLBACK = "go back to the previous EASE version (run again to return)"
HELP_START = "start EASE and open it in its own window"
HELP_ADD_SHORTCUTS = "add the EASE icons to this account's desktop and import summer results"
HELP_IMPORT_FROM = "also import the results of the old EASE copy in this folder"
HELP_STATUS = "show the installed version and install fingerprint"

# ── launchers (.cmd files written into the root; never shipped in a package) ──────────────────
# Names of the launcher files, the command each runs, and whether it gets a desktop icon.
LAUNCHERS = (
    ("Start EASE", "start", True),
    ("Update EASE", "update --pick", True),
    ("Roll back EASE", "rollback", True),
    ("Add EASE to my desktop", "add-shortcuts", False),
)
# What each launcher's window does when the command ends. Update / Roll back / Add icons always
# wait for a key, so the result ("EASE was updated to ...", the release notes) can be read; Start
# EASE closes by itself when EASE stops normally and waits only after a failure.
LAUNCHER_TAILS = {
    "Start EASE": "if errorlevel 1 pause",
    "Update EASE": "pause",
    "Roll back EASE": "pause",
    "Add EASE to my desktop": "pause",
}
# %~dp0 is the folder the .cmd file is in (the EASE root, with a trailing backslash): cmd.exe
# resolves it itself, so a root path with spaces or non-ASCII letters never has to be spelled out
# in this file's code page. {python} is a quoted path ("%~dp0shared\...\python.exe" or an
# absolute path). The manager.old entry lets the launcher still work if an update was cut off in
# the middle of swapping manager folders. Lines end in CRLF.
# The commands sit in ONE parenthesised block that ends with `exit /b`: cmd.exe reads a whole block
# before running it, and otherwise re-reads a running .cmd from a saved byte offset after every
# command — an update rewrites the launchers while "Update EASE.cmd" is running, so a changed
# layout would make cmd run a fragment of the new file. Inside a block every %NAME% is expanded
# when the block is read (before any `set` in it runs), so only %~dp0 is used there, always inside
# quotes (a ")" in the path must not end the block). chcp stays before the block: cmd decodes the
# block with the code page in force when it reads it.
LAUNCHER_TEMPLATE = (
    "@echo off\r\n"
    "rem {title} - written by the EASE installer. Do not edit: it is rewritten by updates.\r\n"
    "{codepage}"
    "setlocal\r\n"
    "(\r\n"
    "cd /d \"%~dp0\"\r\n"
    "set \"PYTHONHOME=\"\r\n"
    "set \"PYTHONPATH=%~dp0manager;%~dp0manager.old\"\r\n"
    "{python} -m ease_manager {command}\r\n"
    "{tail}\r\n"
    "exit /b\r\n"
    ")\r\n"
)
LAUNCHER_UTF8 = "chcp 65001 >nul\r\n"
