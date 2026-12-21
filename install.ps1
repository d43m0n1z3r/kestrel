# kestrel installer — Windows (PowerShell 5+ / 7+).
# Usage:  irm https://raw.githubusercontent.com/daemonizer/kestrel/main/install.ps1 | iex
# Env:    $env:KESTREL_VERSION = "v0.1.0"   (default: latest)
#         $env:KESTREL_INSTALL_DIR = "..."  (default: ~\bin\kestrel)
$ErrorActionPreference = "Stop"

$Repo = "daemonizer/kestrel"
$BinName = "kestrel.exe"

function Say($m) { Write-Host $m }
function Fail($m) { Write-Host "kestrel installer: $m" -ForegroundColor Red; exit 1 }

# ── detect architecture ─────────────────────────────────────────────────────
switch ($env:PROCESSOR_ARCHITECTURE) {
    "AMD64" { $Arch = "x86_64" }
    "ARM64" { $Arch = "aarch64" }
    default { Fail "unsupported architecture '$($env:PROCESSOR_ARCHITECTURE)' (x86_64/arm64 only)" }
}
$Target = "$Arch-pc-windows-msvc"

# ── resolve version ─────────────────────────────────────────────────────────
$Version = $env:KESTREL_VERSION
if (-not $Version) {
    Say "-> resolving latest release..."
    try {
        $rel = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest" `
            -Headers @{ "User-Agent" = "kestrel-installer" }
        $Version = $rel.tag_name
    } catch { Fail "could not resolve the latest release (offline? private repo?)" }
}
if (-not $Version) { Fail "could not resolve the latest release" }
Say "-> kestrel $Version for $Target"

$Asset = "kestrel-$($Version.TrimStart('v'))-$Target.zip"
$Base = "https://github.com/$Repo/releases/download/$Version"
$Url = "$Base/$Asset"

# ── download + verify ───────────────────────────────────────────────────────
$Tmp = New-Item -ItemType Directory -Force -Path (Join-Path $env:TEMP "kestrel-install")
$Zip = Join-Path $Tmp $Asset
Say "-> downloading $Url"
try {
    Invoke-WebRequest -Uri $Url -OutFile $Zip -UserAgent "kestrel-installer"
} catch { Fail "download failed - check that $Asset exists at $Base" }

$ShaUrl = "$Url.sha256"
try {
    $ShaFile = Join-Path $Tmp "$Asset.sha256"
    Invoke-WebRequest -Uri $ShaUrl -OutFile $ShaFile -UserAgent "kestrel-installer"
    $Expected = (Get-Content $ShaFile).Split(" ")[0].Trim()
    $Actual = (Get-FileHash $Zip -Algorithm SHA256).Hash.ToLower()
    if ($Expected -ne $Actual) { Fail "checksum mismatch ($Actual != $Expected)" }
    Say "v checksum verified"
} catch { Say "   (checksum sidecar unavailable - skipping verification)" }

# ── extract + install ───────────────────────────────────────────────────────
Expand-Archive -Path $Zip -DestinationPath $Tmp -Force
$BinSrc = Join-Path $Tmp "kestrel-$($Version.TrimStart('v'))-$Target\$BinName"
if (-not (Test-Path $BinSrc)) { Fail "archive layout unexpected - $BinName not found" }

$InstallDir = if ($env:KESTREL_INSTALL_DIR) {
    $env:KESTREL_INSTALL_DIR
} else {
    Join-Path $HOME "bin\kestrel"
}
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
Copy-Item $BinSrc (Join-Path $InstallDir $BinName) -Force

# ── PATH (user scope) ───────────────────────────────────────────────────────
$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($UserPath -notlike "*$InstallDir*") {
    [Environment]::SetEnvironmentVariable("Path", "$UserPath;$InstallDir", "User")
    Say ""
    Say "NOTE: $InstallDir added to your user PATH."
    Say "      restart your terminal for it to take effect."
}

Say "v installed $InstallDir\$BinName"
Say "  next: run 'kestrel top' - or 'kestrel --help'"
