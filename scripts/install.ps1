<#
Native install on Windows 10/11 (no Docker). Linux/macOS: scripts/install.sh.
Run from the repository folder in PowerShell:

  powershell -ExecutionPolicy Bypass -File scripts\install.ps1                  # server only (inference through Ollama)
  powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -Train           # + PyTorch/PEFT for fine-tuning here
  powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -Train -Autostart  # + start MyLLM when you log in
  powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -RemoveAutostart

-Train installs PyTorch with CUDA when an NVIDIA GPU is present (nvidia-smi), plus bitsandbytes for QLoRA:
the newest CUDA build of PyTorch that the NVIDIA driver supports.
-Python picks the interpreter (e.g. -Python "C:\Python312\python.exe"); by default the py launcher's 3.12/3.13/3.11/3.10.
-TorchIndex overrides the PyTorch wheel index: "cu130", "cu128", ... or "cpu".
Running it again updates the installation (a running MyLLM is stopped first, so its files can be replaced).
#>
param(
    [switch]$Train,
    [switch]$Autostart,
    [switch]$RemoveAutostart,
    [string]$Python = "",
    [string]$TorchIndex = "auto"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root
$TaskName = "MyLLM"
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$Port = if ($env:MYLLM_PORT) { $env:MYLLM_PORT } else { "8000" }

function Invoke-Checked {
    # run a program and stop the install if it fails (PowerShell does not do this for programs by itself)
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "'$Exe $($Arguments -join ' ')' failed with exit code $LASTEXITCODE" }
}

function Find-Python {
    $candidates = @()
    if ($Python) {
        $candidates += , @($Python)
    } else {
        if (Get-Command py -ErrorAction SilentlyContinue) {
            foreach ($version in "3.12", "3.13", "3.11", "3.10", "3") { $candidates += , @("py", "-$version") }
        }
        $candidates += , @("python")
    }
    $check = "import struct, sys; print(sys.version_info >= (3, 10) and struct.calcsize('P') == 8)"
    foreach ($candidate in $candidates) {
        $exe = $candidate[0]
        $rest = @($candidate | Select-Object -Skip 1)
        try {
            $ErrorActionPreference = "Continue"
            $out = & $exe @rest -c $check 2>$null
            if ($LASTEXITCODE -eq 0 -and "$out".Trim() -eq "True") { return , $candidate }
        } catch {
            continue
        }
    }
    return $null
}

function Get-CudaIndexes {
    # PyTorch's CUDA builds, newest first, that the NVIDIA driver supports ("CUDA Version" in nvidia-smi's header):
    # newer PyTorch releases are only built for recent CUDA versions
    $builds = @("cu132", "cu130", "cu128", "cu126")
    $ErrorActionPreference = "Continue"
    $header = (& nvidia-smi 2>$null) -join "`n"
    if ($header -notmatch "CUDA Version:\s*(\d+)\.(\d+)") { return $builds }
    $driver = [int]$Matches[1] * 10 + [int]$Matches[2]
    Write-Host "NVIDIA driver supports CUDA $($Matches[1]).$($Matches[2])"
    $supported = @($builds | Where-Object { [int]$_.Substring(2) -le $driver })
    if ($supported.Count -eq 0) {
        Write-Host "WARNING: this NVIDIA driver is older than every CUDA build of PyTorch: update it (GeForce Experience,"
        Write-Host "         NVIDIA App or https://www.nvidia.com/drivers), then run this again."
        return @("cu126")
    }
    return $supported
}

function Stop-MyLLM {
    # the auto-start loop and every process started from this installation's .venv (server, training job)
    $ErrorActionPreference = "Continue"
    if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
        Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    }
    $venv = Join-Path $Root ".venv\"
    $found = @(Get-CimInstance Win32_Process | Where-Object {
        ($_.ExecutablePath -and $_.ExecutablePath.StartsWith($venv, [StringComparison]::OrdinalIgnoreCase)) -or
        ($_.CommandLine -and $_.CommandLine -like "*myllm-autostart.ps1*")
    })
    foreach ($process in $found) {
        & taskkill.exe /PID $process.ProcessId /T /F 2>&1 | Out-Null
    }
    if ($found.Count -gt 0) { Start-Sleep -Seconds 2 }
    return $found.Count
}

function Register-Autostart {
    $powershell = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
    $loop = Join-Path $Root "scripts\myllm-autostart.ps1"
    $action = New-ScheduledTaskAction -Execute $powershell -WorkingDirectory $Root `
        -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$loop`""
    $user = "$env:USERDOMAIN\$env:USERNAME"
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
    # no time limit, also on battery, normal priority (scheduled tasks run below normal by default)
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -StartWhenAvailable -Priority 5
    $principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
        -Principal $principal -Force `
        -Description "MyLLM server (http://localhost:$Port). Installed by $Root\scripts\install.ps1 -Autostart" | Out-Null
    Start-ScheduledTask -TaskName $TaskName
}

function Wait-Healthy {
    param([int]$Seconds = 90)
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        try {
            $response = Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 "http://127.0.0.1:$Port/healthz"
            if ($response.StatusCode -eq 200) { return $true }
        } catch {
            Start-Sleep -Seconds 2
        }
    }
    return $false
}

if ($RemoveAutostart) {
    $stopped = Stop-MyLLM
    if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Host "Auto-start removed (scheduled task '$TaskName'); stopped $stopped MyLLM process(es)."
    } else {
        Write-Host "No auto-start task '$TaskName' found; stopped $stopped MyLLM process(es)."
    }
    exit 0
}

$py = Find-Python
if (-not $py) {
    Write-Host "Python 3.10 or newer (64-bit) not found. Install Python 3.12 from https://www.python.org/downloads/windows/"
    Write-Host "(tick 'Add python.exe to PATH') or run: winget install -e --id Python.Python.3.12"
    exit 1
}
$pyExe = $py[0]
$pyArgs = @($py | Select-Object -Skip 1)
$version = & $pyExe @pyArgs -c "import sys; print(sys.version.split()[0])"
Write-Host "Using Python $version ($($py -join ' '))"

if (Test-Path $VenvPython) {
    $stopped = Stop-MyLLM
    if ($stopped -gt 0) { Write-Host "Stopped the running MyLLM ($stopped process(es)) so that it can be updated." }
} else {
    Invoke-Checked $pyExe ($pyArgs + @("-m", "venv", ".venv"))
}
Invoke-Checked $VenvPython @("-m", "pip", "install", "-q", "--upgrade", "pip")

if ($Train) {
    $hasNvidia = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
    if ($TorchIndex -ne "auto") {
        $indexes = @($TorchIndex)
    } elseif (-not $hasNvidia) {
        $indexes = @("cpu")
    } else {
        $indexes = Get-CudaIndexes
    }
    $torchReady = $false
    foreach ($index in $indexes) {
        Write-Host "Installing PyTorch ($index build)..."
        & $VenvPython -m pip install torch --index-url "https://download.pytorch.org/whl/$index"
        if ($LASTEXITCODE -eq 0) { $torchReady = $true; break }
        Write-Host "No PyTorch $index build for this Python; trying the next one."
    }
    if (-not $torchReady) {
        throw "No PyTorch build for Python $version from: $($indexes -join ', '). Use Python 3.12 (-Python ...)."
    }
    $extras = if ($hasNvidia) { ".[train,qlora]" } else { ".[train]" }
    Invoke-Checked $VenvPython @("-m", "pip", "install", "-e", $extras)
    $cuda = & $VenvPython -c "import torch; print(torch.__version__, 'CUDA' if torch.cuda.is_available() else 'no CUDA')"
    Write-Host "PyTorch $cuda"
    if ($hasNvidia -and "$cuda" -notmatch " CUDA$") {
        Write-Host "WARNING: an NVIDIA GPU is present but PyTorch cannot use it: update the NVIDIA driver, then run this again."
    }
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        Write-Host "NOTE: git not found. It is needed to export fine-tunes to Ollama (MyLLM downloads llama.cpp's converter"
        Write-Host "      with it): winget install -e --id Git.Git"
    }
} else {
    Invoke-Checked $VenvPython @("-m", "pip", "install", "-e", ".")
}

$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $ollama -and -not (Test-Path (Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"))) {
    Write-Host "NOTE: Ollama not found. Install it from https://ollama.com/download/windows (or: winget install -e --id Ollama.Ollama);"
    Write-Host "      it starts by itself when you log in."
}

Write-Host ""
if ($Autostart) {
    try {
        Register-Autostart
    } catch {
        Write-Host "Could not create the scheduled task: $($_.Exception.Message)"
        Write-Host "Run this from a PowerShell opened with 'Run as administrator', or start MyLLM by hand (below)."
        exit 1
    }
    $data = if ($env:MYLLM_DATA_DIR) { $env:MYLLM_DATA_DIR } else { Join-Path $Root "data" }
    $healthy = Wait-Healthy
    if ($healthy) {
        Write-Host "MyLLM is running at http://localhost:$Port and starts by itself when you log in."
    } else {
        Write-Host "The scheduled task was created but MyLLM did not answer within 90 seconds. End of $data\myllm.log:"
        if (Test-Path "$data\myllm.log") { Get-Content "$data\myllm.log" -Tail 20 }
    }
    Write-Host "Log: $data\myllm.log   Stop: Stop-ScheduledTask $TaskName   Start: Start-ScheduledTask $TaskName"
    Write-Host "Remove: powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -RemoveAutostart"
    if (-not $healthy) { exit 1 }
} elseif (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
    Start-ScheduledTask -TaskName $TaskName  # stopped above for the update
    Write-Host "Updated. MyLLM was started again by its scheduled task: http://localhost:$Port"
} else {
    Write-Host "Installed. Start the server with:"
    Write-Host "  .venv\Scripts\myllm serve"
    Write-Host "Start it when you log in (and restart it if it stops): run this again with -Autostart"
}
Write-Host "Admin token for the dashboard:"
Write-Host "  .venv\Scripts\myllm token"
