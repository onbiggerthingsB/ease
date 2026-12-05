# ─────────────────────────────────────────────────────────────────────────────
# EASE affect-analysis — environment setup for Windows (PowerShell).
# Rebuilds the THREE isolated venvs (.venv, .venv-face, .venv-outcomes) from the
# pinned lockfiles. The venvs are NOT copied between machines — they are rebuilt.
#
# Requires: internet access. Uses `uv` (>= 0.13.4 - older versions are blocked, see
# $UvMin below), which installs a user-local Python 3.11 (no admin needed for the
# Python side). The only system dependencies are ffmpeg and the Microsoft Visual C++
# 2015-2022 x64 runtime (checked FIRST, before the ~2 GB download).
#
# Must stay valid for Windows PowerShell 5.1: no '&&' / '||', no ternary, and ASCII-only
# outside comments (5.1 reads a BOM-less script as ANSI, so a UTF-8 dash inside a string
# can turn into a quote character and break parsing).
#
# Usage (in PowerShell):   powershell -ExecutionPolicy Bypass -File setup.ps1
# ─────────────────────────────────────────────────────────────────────────────
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Say($m)  { Write-Host "`n== $m ==" -ForegroundColor Cyan }
function Warn($m) { Write-Host "WARNING: $m" -ForegroundColor Yellow }

# uv >= 0.13.4 is REQUIRED - GHSA-hq85-5cpj-mr62 (critical, 2026-10-20): older uv ships a
# bundled CA store that still trusts an emSign root whose intermediate-CA keys are
# compromised, so a network attacker could impersonate PyPI / python.org while uv downloads
# the stack. Keep in sync with UV_MIN in setup.sh (test_install_hardening.py checks).
$UvMin = [version]"0.13.4"

# "uv 0.13.6 (329bf9448 2026-10-26 x86_64-pc-windows-msvc)" -> [version]0.13.6 ; $null if absent/unparseable
function Get-UvVersion {
  $line = ""
  try { $line = [string](& uv --version | Select-Object -First 1) } catch { return $null }
  if ($line -match '^uv\s+(\d+)\.(\d+)\.(\d+)') {
    return [version]("{0}.{1}.{2}" -f $Matches[1], $Matches[2], $Matches[3])
  }
  return $null
}

# Exact upgrade command when a PACKAGE MANAGER installed this uv (those builds cannot
# 'uv self update'); "" for the standalone installer / unknown.
function Get-UvUpgradeHint($uvPath) {
  if (-not $uvPath) { return "" }
  if ($uvPath -match '\\WinGet\\')     { return 'winget upgrade --id astral-sh.uv -e' }
  if ($uvPath -match '\\scoop\\')      { return 'scoop update uv' }
  if ($uvPath -match '\\chocolatey\\') { return 'choco upgrade uv' }
  if ($uvPath -match '\\pipx\\')       { return 'pipx upgrade uv' }
  $dir = Split-Path -Parent $uvPath
  if (-not $dir) { return "" }
  $pythons = @(Join-Path $dir "python.exe")
  $envRoot = Split-Path -Parent $dir
  if ($envRoot) {
    if (Test-Path (Join-Path $envRoot "conda-meta\uv-*.json")) { return "conda update -p `"$envRoot`" uv" }
    $pythons += Join-Path $envRoot "python.exe"
  }
  # pip puts uv.exe in <python>\Scripts\ (base install) or <venv>\Scripts\ next to python.exe
  foreach ($py in $pythons) {
    if (Test-Path $py) { return "& `"$py`" -m pip install --upgrade `"uv>=$UvMin`"" }
  }
  return ""
}

# PyTorch on Windows needs the Microsoft Visual C++ 2015-2022 x64 runtime (msvcp140.dll,
# vcruntime140.dll); without it 'import torch' dies with "DLL load failed". Registry first
# (both registry views), then the DLLs themselves in the 64-bit System32.
function Test-VCRedistX64 {
  $keys = @('HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64',
            'HKLM:\SOFTWARE\WOW6432Node\Microsoft\VisualStudio\14.0\VC\Runtimes\x64')
  foreach ($k in $keys) {
    try {
      $p = Get-ItemProperty -Path $k -Name Installed -ErrorAction Stop
      if ($p.Installed -eq 1) { return $true }
    } catch { }
  }
  # a 32-bit PowerShell on 64-bit Windows sees SysWOW64 as "System32"; "Sysnative" is the real one
  $sys = Join-Path $env:SystemRoot "System32"
  if ([Environment]::Is64BitOperatingSystem -and (-not [Environment]::Is64BitProcess)) {
    $sys = Join-Path $env:SystemRoot "Sysnative"
  }
  return ((Test-Path (Join-Path $sys "vcruntime140.dll")) -and (Test-Path (Join-Path $sys "msvcp140.dll")))
}

Say "0/5  Platform checks (before the ~2 GB download)"
# Native CPU: inside an x64-emulated shell on ARM64, PROCESSOR_ARCHITECTURE says AMD64, but
# the machine-wide value in the registry (and PROCESSOR_ARCHITEW6432) still say ARM64.
$cpu = $env:PROCESSOR_ARCHITECTURE
if ($env:PROCESSOR_ARCHITEW6432) { $cpu = $env:PROCESSOR_ARCHITEW6432 }
try {
  $sysEnv = Get-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Environment' -Name PROCESSOR_ARCHITECTURE -ErrorAction Stop
  if ($sysEnv.PROCESSOR_ARCHITECTURE) { $cpu = $sysEnv.PROCESSOR_ARCHITECTURE }
} catch { }
if ($cpu -eq "ARM64") {
  Warn "Windows on ARM64 detected - this target is UNTESTED."
  Write-Host "    The pinned PyTorch / OpenCV builds are x64; the install may fail, or run slowly under"
  Write-Host "    x64 emulation. The supported target is a Windows x64 (Intel/AMD) PC. Continuing anyway..."
} else {
  Write-Host "  CPU architecture: $cpu"
}
if (-not (Test-VCRedistX64)) {
  Warn "Microsoft Visual C++ 2015-2022 Redistributable (x64) NOT found."
  Write-Host "    PyTorch needs it (msvcp140.dll / vcruntime140.dll); without it 'import torch' fails with"
  Write-Host "    'DLL load failed'. Install it (needs admin, ~25 MB - or ask MGH IT), then re-run setup.ps1:"
  Write-Host "        https://aka.ms/vs/17/release/vc_redist.x64.exe"
  Write-Host "        or:  winget install Microsoft.VCRedist.2015+.x64"
  exit 1
}
Write-Host "  found the Microsoft Visual C++ 2015-2022 x64 runtime"

Say "1/5  uv (Python toolchain manager) - need >= $UvMin"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  Write-Host "uv not found - installing user-local (no admin)..."
  powershell -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
  $env:Path = "$env:USERPROFILE\.local\bin;$env:USERPROFILE\.cargo\bin;$env:Path"
}
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  Warn "uv still not on PATH. Open a NEW PowerShell window and re-run setup.ps1."
  exit 1
}
$uvHave = Get-UvVersion
if (($null -eq $uvHave) -or ($uvHave -lt $UvMin)) {
  $uvPath = (Get-Command uv -CommandType Application | Select-Object -First 1).Source
  $uvShown = "$uvHave"
  if (-not $uvShown) { $uvShown = "(unknown version)" }
  Warn "uv $uvShown at $uvPath is older than $UvMin - vulnerable to GHSA-hq85-5cpj-mr62 (trusts a compromised emSign root CA)."
  $hint = Get-UvUpgradeHint $uvPath
  if (-not $hint) {
    # standalone installer (the usual case) -> it can update itself; re-checked below either way.
    # A failed self-update is a non-zero exit code, which does not throw in PowerShell 5.1.
    Write-Host "  updating with: uv self update"
    uv self update
    $uvHave = Get-UvVersion
  }
  if (($null -eq $uvHave) -or ($uvHave -lt $UvMin)) {
    if ($hint) {
      Warn "This uv was installed by a package manager, so setup cannot update it. Upgrade it, then re-run setup.ps1:"
      Write-Host "    $hint"
    } else {
      Warn "Could not update uv automatically ('uv self update' failed - offline, GitHub rate limit, or not a standalone install)."
      Write-Host "    Update it, then re-run setup.ps1:  uv self update"
      Write-Host '    or reinstall the standalone uv:   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"'
      Write-Host "    (installed via winget / scoop / pip?  winget upgrade --id astral-sh.uv -e  |  scoop update uv  |  pip install --upgrade uv)"
    }
    exit 1
  }
}
uv --version

Say "2/5  Python 3.11 (uv-managed - no admin)"
uv python install 3.11

Say "3/5  Rebuild the three venvs from the lockfiles"
function Build($venv, $lock) {
  Write-Host "  -> $venv   (from $lock)"
  if (Test-Path $venv) { Remove-Item -Recurse -Force $venv }
  # $ErrorActionPreference="Stop" does NOT catch native (uv) non-zero exits on
  # Windows PowerShell 5.1, so check $LASTEXITCODE explicitly — otherwise a failed
  # wheel/download silently leaves a half-built venv and the script marches on.
  uv venv $venv --python 3.11
  if ($LASTEXITCODE -ne 0) { throw "uv venv failed for $venv" }
  uv pip install -r $lock --python "$venv\Scripts\python.exe"
  if ($LASTEXITCODE -ne 0) { throw "uv pip install failed for $lock (no wheel for this OS, or a network drop?)" }
}
Build ".venv"          "requirements-main.lock"
Build ".venv-face"     "requirements-face.lock"
Build ".venv-outcomes" "requirements-outcomes.lock"

Say "4/5  System dependency: ffmpeg / ffprobe (needed for the VOICE channel)"
if ((Get-Command ffmpeg -ErrorAction SilentlyContinue) -and (Get-Command ffprobe -ErrorAction SilentlyContinue)) {
  Write-Host "  found ffmpeg + ffprobe on PATH"
} else {
  Warn "ffmpeg / ffprobe NOT on PATH."
  Write-Host "    With winget:  winget install Gyan.FFmpeg"
  Write-Host "    No admin:     download a static build from https://www.gyan.dev/ffmpeg/builds/,"
  Write-Host "                  unzip, and add its bin\ folder to your PATH. See MIGRATION.md."
}

Say "5/5  Verify the install (packages, ffmpeg, platform, weights SHA-256)"
& ".venv\Scripts\python.exe" verify_install.py
if ($LASTEXITCODE -ne 0) { Warn "verification reported issues - read the FAIL lines above." }

Write-Host "`nSetup complete. Start the app with:"
Write-Host "    .venv\Scripts\python.exe app.py        # then open http://127.0.0.1:7860"
