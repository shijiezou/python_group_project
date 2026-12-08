param(
    [string]$WorkDirectory,
    [string]$OutputDirectory,
    [string]$Wheelhouse,
    [string]$NsisCompiler,
    [string]$MarketHistory,
    [switch]$SkipArchive
)

$ErrorActionPreference = 'Stop'
$project = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (!$WorkDirectory) {
    $WorkDirectory = Join-Path ([IO.Path]::GetTempPath()) ('simex-desktop-' + [guid]::NewGuid().ToString('N'))
}
if (!$OutputDirectory) { $OutputDirectory = Join-Path $project 'dist' }
$WorkDirectory = [IO.Path]::GetFullPath($WorkDirectory)
$OutputDirectory = [IO.Path]::GetFullPath($OutputDirectory)
if (!$MarketHistory) { $MarketHistory = Join-Path $project 'data/bundled/market_history.sqlite3' }
if (!(Test-Path -LiteralPath $MarketHistory)) {
    throw 'Build the offline history first with python -m scripts.build_market_history, or pass -MarketHistory.'
}

function New-Directory([string]$Path) {
    [void][IO.Directory]::CreateDirectory($Path)
}

function Invoke-Checked([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Executable exited with $LASTEXITCODE" }
}

function Get-VerifiedArchive([string]$Name, [string]$Url, [string]$Sha256) {
    $path = Join-Path $WorkDirectory $Name
    if (!(Test-Path -LiteralPath $path)) {
        $download = 'from urllib.request import urlretrieve; import sys; urlretrieve(sys.argv[1], sys.argv[2])'
        Invoke-Checked python @('-c', $download, $Url, ($path + '.part'))
        Move-Item -LiteralPath ($path + '.part') -Destination $path
    }
    if ((Get-FileHash -LiteralPath $path).Hash -ne $Sha256) { throw "Unexpected SHA-256 for $path" }
    return $path
}

function Copy-ProjectFiles([string]$From, [string]$To, [switch]$Compiled) {
    $source = Join-Path $From 'src'
    foreach ($file in (Get-ChildItem -LiteralPath $source -Recurse -File)) {
        $relative = $file.FullName.Substring($From.Length + 1)
        if ($relative -match '\\__pycache__\\') { continue }
        $isAsset = $relative -match '^src\\terminal\\static\\'
        $extensions = if ($Compiled) { @('.py', '.pyd') } else { @('.py', '.pyx') }
        if (!$isAsset -and $file.Extension -notin $extensions) { continue }
        $target = Join-Path $To $relative
        New-Directory ([IO.Path]::GetDirectoryName($target))
        Copy-Item -LiteralPath $file.FullName -Destination $target
    }
}

$stage = Join-Path $WorkDirectory ('stage-' + [guid]::NewGuid().ToString('N'))
$sourceStage = Join-Path $stage 'build-src'
$bundle = Join-Path $stage 'SIMEX'
$app = Join-Path $bundle 'app'
$runtime = Join-Path $bundle 'runtime'
$sdk = Join-Path $stage 'webview2'
foreach ($directory in @($sourceStage, $app, $runtime, $sdk, $OutputDirectory)) { New-Directory $directory }

Invoke-Checked python @('-c', 'import struct, sys; assert sys.platform == "win32" and sys.version_info[:2] == (3, 13) and struct.calcsize("P") == 8')
$pythonArchive = Get-VerifiedArchive 'python-embed.zip' 'https://www.python.org/ftp/python/3.13.7/python-3.13.7-embed-amd64.zip' 'F6CCA216A359BE84797CABB54149CE5E062AFB16CC7567EB7FC51CACB2D86B65'
$sdkArchive = Get-VerifiedArchive 'webview2.nupkg' 'https://api.nuget.org/v3-flatcontainer/microsoft.web.webview2/1.0.4370.26/microsoft.web.webview2.1.0.4370.26.nupkg' '1C0DACAC84B70109B3FD42F90C53A0BA942ABC3A87590D7A4E0CCD86E4A06CF4'

Copy-ProjectFiles $project $sourceStage
Copy-Item -LiteralPath (Join-Path $project 'setup_cython.py') -Destination $sourceStage
Push-Location $sourceStage
try { Invoke-Checked python @('setup_cython.py', 'build_ext', '--inplace') }
finally { Pop-Location }
Copy-ProjectFiles $sourceStage $app -Compiled
$checkHistory = 'import sqlite3,sys; db=sqlite3.connect(sys.argv[1]); rows=db.execute("SELECT COUNT(*) FROM bars WHERE period=''1d'' GROUP BY symbol").fetchall(); assert len(rows)==100 and min(n for n, in rows)>=650; assert db.execute("PRAGMA quick_check").fetchone()==("ok",)'
Invoke-Checked python @('-c', $checkHistory, $MarketHistory)
New-Directory (Join-Path $app 'assets')
Copy-Item -LiteralPath $MarketHistory -Destination (Join-Path $app 'assets/market_history.sqlite3')
New-Directory (Join-Path $app 'desktop')
Copy-Item -LiteralPath (Join-Path $project 'desktop/backend.py') -Destination (Join-Path $app 'desktop/backend.py')

Invoke-Checked python @('-m', 'zipfile', '-e', $pythonArchive, $runtime)
@('python313.zip', '.', 'Lib\site-packages', '..\app', 'import site') |
    Set-Content -LiteralPath (Join-Path $runtime 'python313._pth') -Encoding ascii
$deps = @('-m', 'pip', 'install', '--disable-pip-version-check', '--only-binary=:all:', '--no-compile',
    '--target', (Join-Path $runtime 'Lib/site-packages'), '--requirement', (Join-Path $project 'desktop/requirements-runtime.txt'))
if ($Wheelhouse) { $deps += @('--no-index', '--find-links', $Wheelhouse) }
Invoke-Checked python $deps

Invoke-Checked python @('-m', 'zipfile', '-e', $sdkArchive, $sdk)
$core = Join-Path $sdk 'lib/net462/Microsoft.Web.WebView2.Core.dll'
$forms = Join-Path $sdk 'lib/net462/Microsoft.Web.WebView2.WinForms.dll'
$loader = Join-Path $sdk 'runtimes/win-x64/native/WebView2Loader.dll'
foreach ($library in @($core, $forms, $loader)) { Copy-Item -LiteralPath $library -Destination $bundle }
Copy-Item -LiteralPath (Join-Path $sdk 'LICENSE.txt') -Destination (Join-Path $bundle 'WebView2-LICENSE.txt')
$csc = Join-Path $env:WINDIR 'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
Invoke-Checked $csc @('/nologo', '/target:winexe', '/platform:x64', '/optimize+', '/codepage:65001',
    ('/out:' + (Join-Path $bundle 'SIMEX.exe')), '/reference:System.Windows.Forms.dll', '/reference:System.Drawing.dll',
    ('/reference:' + $core), ('/reference:' + $forms), (Join-Path $project 'desktop/Program.cs'))
Copy-Item -LiteralPath (Join-Path $project 'desktop/README.md') -Destination (Join-Path $bundle 'README.md')
Invoke-Checked (Join-Path $runtime 'python.exe') @('-B', '-c', 'import numpy, numba, pyarrow, duckdb, ray; from src.matching._fast_core import FastClearingExchange')

if (!$SkipArchive) {
    $archive = Join-Path $OutputDirectory 'SIMEX-Windows-x64.zip'
    Invoke-Checked tar.exe @('-a', '-cf', $archive, '-C', $stage, 'SIMEX')
}
if ($NsisCompiler) {
    $webviewInstaller = Join-Path $WorkDirectory 'MicrosoftEdgeWebview2RuntimeInstallerX64.exe'
    if (!(Test-Path -LiteralPath $webviewInstaller)) {
        Invoke-Checked curl.exe @('--fail', '--location', '--retry', '2', '--output',
            ($webviewInstaller + '.part'), 'https://go.microsoft.com/fwlink/p/?LinkId=2124701')
        Move-Item -LiteralPath ($webviewInstaller + '.part') -Destination $webviewInstaller
    }
    $signature = Get-AuthenticodeSignature -LiteralPath $webviewInstaller
    if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch 'CN=Microsoft Corporation') {
        throw 'The offline WebView2 installer does not have a valid Microsoft signature'
    }
    $installer = Join-Path $OutputDirectory 'SIMEX-Setup-x64.exe'
    Invoke-Checked $NsisCompiler @("/DPAYLOAD=$bundle", "/DARTIFACT=$installer",
        "/DWEBVIEW_INSTALLER=$webviewInstaller", (Join-Path $project 'desktop/setup.nsi'))
}
Write-Output "Bundle: $bundle"
