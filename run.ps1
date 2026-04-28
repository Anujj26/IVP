$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$runtimePackages = Join-Path $root ".runtime-packages"
$deps = Join-Path $root ".deps"

if (Test-Path -LiteralPath $runtimePackages) {
    $env:PYTHONPATH = "$runtimePackages;$root"
} elseif (Test-Path -LiteralPath $deps) {
    $env:PYTHONPATH = "$deps;$root"
} else {
    $env:PYTHONPATH = $root
}

python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
