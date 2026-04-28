$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$deps = Join-Path $root ".deps"

if (Test-Path -LiteralPath $deps) {
    $env:PYTHONPATH = "$deps;$root"
} else {
    $env:PYTHONPATH = $root
}

python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

