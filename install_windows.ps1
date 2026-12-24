# Windows installer for Halo: builds Halo from source in its own conda environment.
#
# In a PowerShell window (not cmd):
#   irm https://raw.githubusercontent.com/gianlumolinari/Halo/main/install_windows.ps1 | iex
# Or from a downloaded copy of the repository:
#   powershell -ExecutionPolicy Bypass -File .\install_windows.ps1
#
# What it does: downloads Halo into %USERPROFILE%\Halo, installs Miniforge (conda)
# if no conda is found, creates the conda environment "halo" from environment.yml,
# compiles the Fortran kernels, downloads the SPICE kernels and puts a Halo shortcut
# on the Desktop. Nothing needs administrator rights. The first run takes 15-30 min.
#
# The file is plain ASCII on purpose: Windows PowerShell 5.1 misreads other characters.
param(
    [string]$EnvName = "halo",
    [string]$InstallDir = "$env:USERPROFILE\Halo"
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"     # the progress bar makes downloads very slow in PowerShell 5.1
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

function Stop-Install([string]$Why) {
    # throw, not exit: with "irm | iex" an exit would close the window before the message can be read
    Write-Host ""
    Write-Host "Halo install stopped: $Why" -ForegroundColor Red
    Write-Host "Please send a screenshot of this window to the author." -ForegroundColor Red
    throw "Halo install stopped: $Why"
}

Write-Host "Halo installer for Windows" -ForegroundColor Cyan
Write-Host "--------------------------" -ForegroundColor Cyan

# ---- 1. Source code: the folder this script is in, or a fresh download of the main branch
$ScriptPath = $MyInvocation.MyCommand.Path
if ($ScriptPath -and (Test-Path (Join-Path (Split-Path -Parent $ScriptPath) "pyproject.toml"))) {
    $RootDir = Split-Path -Parent $ScriptPath
    Write-Host "[1/6] Using the source in $RootDir"
} else {
    $RootDir = $InstallDir
    Write-Host "[1/6] Downloading Halo into $RootDir ..."
    $tmp = Join-Path $env:TEMP ("halo_" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $tmp | Out-Null
    $zip = Join-Path $tmp "halo.zip"
    try {
        Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/gianlumolinari/Halo/archive/refs/heads/main.zip" -OutFile $zip
    } catch {
        Stop-Install "could not download Halo from GitHub ($($_.Exception.Message))"
    }
    Expand-Archive -Path $zip -DestinationPath $tmp -Force
    $src = Join-Path $tmp "Halo-main"
    New-Item -ItemType Directory -Force -Path $RootDir | Out-Null
    # copy over an earlier install without deleting its build folder or downloaded kernels
    robocopy $src $RootDir /E /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { Stop-Install "could not copy the files into $RootDir" }
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}

# ---- 2. conda: an existing installation, or Miniforge installed for this user only
$conda = $null
$cmd = Get-Command conda.exe -ErrorAction SilentlyContinue
if ($cmd) { $conda = $cmd.Source }
if (-not $conda) {
    foreach ($c in @("$env:USERPROFILE\miniforge3\Scripts\conda.exe",
                     "$env:USERPROFILE\mambaforge\Scripts\conda.exe",
                     "$env:USERPROFILE\miniconda3\Scripts\conda.exe",
                     "$env:USERPROFILE\anaconda3\Scripts\conda.exe",
                     "$env:LOCALAPPDATA\miniforge3\Scripts\conda.exe",
                     "$env:LOCALAPPDATA\miniconda3\Scripts\conda.exe",
                     "C:\ProgramData\miniforge3\Scripts\conda.exe",
                     "C:\ProgramData\miniconda3\Scripts\conda.exe",
                     "C:\ProgramData\anaconda3\Scripts\conda.exe")) {
        if (Test-Path $c) { $conda = $c; break }
    }
}
if (-not $conda) {
    Write-Host "[2/6] No conda found: installing Miniforge for this user (about 90 MB) ..."
    $mf = Join-Path $env:TEMP "Miniforge3-Windows-x86_64.exe"
    try {
        Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Windows-x86_64.exe" -OutFile $mf
    } catch {
        Stop-Install "could not download Miniforge ($($_.Exception.Message))"
    }
    $target = "$env:USERPROFILE\miniforge3"
    Start-Process -Wait -FilePath $mf -ArgumentList "/InstallationType=JustMe", "/RegisterPython=0", "/AddToPath=0", "/S", "/D=$target"
    $conda = "$target\Scripts\conda.exe"
    if (-not (Test-Path $conda)) { Stop-Install "Miniforge did not install into $target" }
} else {
    Write-Host "[2/6] Using conda at $conda"
}
$condaRoot = Split-Path -Parent (Split-Path -Parent $conda)

# ---- 3. The conda environment, from environment.yml (the same file the Windows CI builds with)
$envs = (& $conda env list --json | Out-String | ConvertFrom-Json).envs
$haveEnv = $false
foreach ($e in $envs) { if ((Split-Path -Leaf $e) -eq $EnvName) { $haveEnv = $true } }
if (-not $haveEnv) {
    Write-Host "[3/6] Creating the conda environment '$EnvName' (several GB of packages; the longest step) ..."
    & $conda env create -n $EnvName -f (Join-Path $RootDir "environment.yml")
    if ($LASTEXITCODE -ne 0) { Stop-Install "conda could not create the environment '$EnvName'" }
} else {
    Write-Host "[3/6] The conda environment '$EnvName' already exists: reusing it"
}

# ---- 4. Build the Fortran kernels and install Halo (editable, so updates need no reinstall of conda packages)
Write-Host "[4/6] Compiling the Fortran kernels and installing Halo ..."
Push-Location $RootDir
& $conda run --no-capture-output -n $EnvName python -m pip install --no-build-isolation -e . "-Cbuild-dir=build"
$pipCode = $LASTEXITCODE
Pop-Location
if ($pipCode -ne 0) { Stop-Install "the build of Halo failed (see the messages above)" }

# ---- 5. SPICE kernels (about 32 MB); the application can also fetch them at first launch
Write-Host "[5/6] Downloading the SPICE kernels ..."
& $conda run --no-capture-output -n $EnvName halo kernels fetch
if ($LASTEXITCODE -ne 0) {
    Write-Host "      Kernel download failed; the application will offer it again at first launch." -ForegroundColor Yellow
}
& $conda run -n $EnvName python -c "import halo, halo._kernels; print('Halo ' + halo.__version__ + ' installed')"
if ($LASTEXITCODE -ne 0) { Stop-Install "Halo is installed but does not import" }

# ---- 6. Launcher and Desktop shortcut. The launcher activates the environment first (the Fortran
#         and Qt libraries are found only then) and keeps a minimised console with any error message.
Write-Host "[6/6] Creating the Desktop shortcut ..."
$bat = Join-Path $RootDir "Halo.bat"
$lines = @(
    "@echo off",
    "call `"$condaRoot\Scripts\activate.bat`" $EnvName",
    "python -m halo.gui",
    "if errorlevel 1 pause"
)
Set-Content -Path $bat -Value $lines -Encoding ASCII
try {
    $desktop = [Environment]::GetFolderPath("Desktop")
    $ws = New-Object -ComObject WScript.Shell
    $sc = $ws.CreateShortcut((Join-Path $desktop "Halo.lnk"))
    $sc.TargetPath = $bat
    $sc.WorkingDirectory = $RootDir
    $sc.WindowStyle = 7
    $icon = Join-Path $RootDir "src\halo\gui\icon.ico"
    if (Test-Path $icon) { $sc.IconLocation = $icon }
    $sc.Description = "Halo"
    $sc.Save()
    Write-Host "      Shortcut: $desktop\Halo.lnk" -ForegroundColor Green
} catch {
    Write-Host "      No shortcut created; start Halo with $bat" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Done. Double-click Halo on the Desktop (or run $bat)." -ForegroundColor Green
