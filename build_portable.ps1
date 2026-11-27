# Build the portable package from the project environment.
$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $ProjectDir
$PythonPath = Join-Path $ProjectDir ".venv\Scripts\python.exe"
$env:TEMP = Join-Path $ProjectDir ".tmp"
$env:TMP = $env:TEMP
$env:PYINSTALLER_CONFIG_DIR = Join-Path $ProjectDir ".tmp\pyinstaller-cache"
$env:PYTHONUTF8 = "1"
New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null
& $PythonPath -m PyInstaller --noconfirm --distpath dist --workpath build RAGPortable.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed." }
foreach ($name in @("rag.bat", "portable.json", "PORTABLE_README.txt")) {
    Copy-Item -LiteralPath (Join-Path $ProjectDir $name) -Destination (Join-Path $ProjectDir "dist\RAGPortable\$name") -Force
}
Write-Host "Portable folder ready: dist\RAGPortable"
& $PythonPath (Join-Path $ProjectDir "package_portable.py")
if ($LASTEXITCODE -ne 0) { throw "Archive packaging failed." }
