<#
Install SnapSlide globally for the current Windows user (no Admin required).

What this script does:
1. Installs snapslide into .venv in editable mode (`snapslide.exe` inside .venv\Scripts).
2. Creates %USERPROFILE%\.local\bin\snapslide.cmd so you can run `snapslide`
   from ANY PowerShell or Command Prompt folder.
3. Adds %USERPROFILE%\.local\bin to your User PATH (if not already present).
4. Creates a "SnapSlide" shortcut on your Desktop.
#>

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvPythonW = Join-Path $ProjectRoot ".venv\Scripts\pythonw.exe"
$VenvPython  = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    throw "Python venv not found at $VenvPython. Create it first with: py -3.11 -m venv .venv"
}

Write-Host "[1/4] Installing snapslide editable package into .venv..."
& $VenvPython -m pip install --no-deps -e $ProjectRoot
if ($LASTEXITCODE -ne 0) {
    throw "Editable install failed with exit code $LASTEXITCODE."
}

$BinDir = Join-Path $env:USERPROFILE ".local\bin"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

$ShimPath = Join-Path $BinDir "snapslide.cmd"
$ShimContent = "@echo off`r`nstart `"`" `"$VenvPythonW`" -m snapslide.main %*`r`n"
Set-Content -Path $ShimPath -Value $ShimContent -Encoding ASCII
Write-Host "[2/4] Created global command shim: $ShimPath"

# Add CLI-friendly version that keeps stdout attached when flags like --cli are passed
$CliShimPath = Join-Path $BinDir "snapslide-cli.cmd"
$CliShimContent = "@echo off`r`n`"$VenvPython`" `"$ProjectRoot\snap_next.py`" %*`r`n"
Set-Content -Path $CliShimPath -Value $CliShimContent -Encoding ASCII
Write-Host "      Created CLI shim: $CliShimPath"

$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not $UserPath) { $UserPath = "" }
$Parts = $UserPath -split ";" | Where-Object { $_ -ne "" }
if ($Parts -notcontains $BinDir) {
    $NewPath = ($Parts + $BinDir) -join ";"
    [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
    Write-Host "[3/4] Added $BinDir to User PATH (restart open terminals to pick it up)."
} else {
    Write-Host "[3/4] $BinDir is already on User PATH."
}

$Desktop = [Environment]::GetFolderPath("Desktop")
$ShortcutPath = Join-Path $Desktop "SnapSlide.lnk"
$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $VenvPythonW
$Shortcut.Arguments = "-m snapslide.main"
$Shortcut.WorkingDirectory = $ProjectRoot
$Shortcut.Description = "SnapSlide — Finger-Snap Presentation Controller"
$Shortcut.Save()
Write-Host "[4/4] Created Desktop shortcut: $ShortcutPath"

Write-Host ""
Write-Host "Done! You can now:"
Write-Host "  - Double-click 'SnapSlide' on your Desktop"
Write-Host "  - Run 'snapslide' from any new PowerShell/CMD window"
Write-Host "  - Run 'snapslide-cli' for the terminal snap logger version"
