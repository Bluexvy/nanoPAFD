# Run the CPU demo in this machine's isolated WSL test environment.
$ErrorActionPreference = "Stop"
Push-Location -LiteralPath $PSScriptRoot
try {
    wsl.exe -d Ubuntu-24.04 -- bash -lc 'export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1; exec "$HOME/.cache/nanopaf/venv/bin/python" -m examples.smoke'
    if ($LASTEXITCODE -ne 0) { throw "nanoPAF CPU smoke failed ($LASTEXITCODE)" }
} finally {
    Pop-Location
}
