param([string]$Python = $env:PYTHON, [int]$Port = 8010, [switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not $Python) {
    $candidatePython = Join-Path $env:LOCALAPPDATA 'Programs/Python/Python310/python.exe'
    if (Test-Path -LiteralPath $candidatePython) { $Python = $candidatePython }
    else { $Python = (Get-Command python -ErrorAction Stop).Source }
}
if (-not (Test-Path -LiteralPath $Python)) { throw 'Python executable unavailable. Pass -Python with an existing interpreter path.' }
$launcherArguments = @('-B', '-m', 'src.api.launch', '--port', "$Port")
if ($CheckOnly) { $launcherArguments += '--check' }
& $Python @launcherArguments
exit $LASTEXITCODE
