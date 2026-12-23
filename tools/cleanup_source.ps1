# Preview by default. Close the application before applying.
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [switch]$Apply,
    [switch]$IncludeBuild
)

$root = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path (Join-Path $root 'main.py'))) {
    throw "Project root not found: $root"
}
$targets = @()
$rootCache = Join-Path $root '__pycache__'
if (Test-Path -LiteralPath $rootCache) {
    $targets += Get-Item -LiteralPath $rootCache
}
foreach ($folder in @('app_gui','src','mobile_receiver','tests','tools','lib\vietocr')) {
    $dir = Join-Path $root $folder
    if (Test-Path -LiteralPath $dir) {
        $targets += Get-ChildItem -LiteralPath $dir -Directory -Recurse -Filter '__pycache__' -ErrorAction Stop
        $targets += Get-ChildItem -LiteralPath $dir -File -Recurse -Filter '*.pyc' -ErrorAction Stop |
            Where-Object { $_.FullName -notmatch '[\\/]__pycache__[\\/]' }
    }
}
if ($IncludeBuild) {
    foreach ($name in @('build','dist')) {
        $dir = Join-Path $root $name
        if (Test-Path -LiteralPath $dir) {
            $targets += Get-Item -LiteralPath $dir
        }
    }
}
foreach ($item in ($targets | Sort-Object { $_.FullName.Length } -Descending | Get-Unique -AsString)) {
    if (-not (Test-Path -LiteralPath $item.FullName)) { continue }
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
        Write-Warning "Skip reparse point: $($item.FullName)"
        continue
    }
    if ($Apply -and $PSCmdlet.ShouldProcess($item.FullName, 'Remove generated file/cache')) {
        Remove-Item -LiteralPath $item.FullName -Recurse -Force -ErrorAction Stop
    } else {
        Write-Host "[PREVIEW] $($item.FullName)"
    }
}
Write-Host "Finished. Models, source, config, input, output, received, and assets were not removed."
