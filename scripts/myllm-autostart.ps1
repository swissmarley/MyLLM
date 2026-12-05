# Keeps "myllm serve" running: started when you log in by the MyLLM scheduled task that
# "scripts\install.ps1 -Autostart" creates, it starts the server again 5 seconds after it stops.
# Output: <data folder>\myllm.log (data folder = MYLLM_DATA_DIR, default: data\ in this repository).
# Settings: user environment variables (MYLLM_*, HF_TOKEN...), read when the task starts.
$ErrorActionPreference = "Continue"
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$data = if ($env:MYLLM_DATA_DIR) { $env:MYLLM_DATA_DIR } else { Join-Path $Root "data" }
$log = Join-Path $data "myllm.log"
while ($true) {
    & (Join-Path $Root ".venv\Scripts\myllm.exe") serve --log-file $log
    Start-Sleep -Seconds 5
}
