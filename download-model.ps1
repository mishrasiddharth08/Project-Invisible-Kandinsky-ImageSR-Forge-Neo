param(
    [string]$ModelDirectory = (Join-Path $PSScriptRoot '..\..\models\KandinskySR')
)
$ErrorActionPreference = 'Stop'
function Get-ModelChecksum([string]$Path) {
    $sha = [Security.Cryptography.SHA256]::Create()
    $stream = [IO.File]::OpenRead($Path)
    try {
        return [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-', '')
    } finally {
        $stream.Dispose()
        $sha.Dispose()
    }
}
$name = 'kandinsky_imagesr_2.0.safetensors'
$expected = '56e2a496735be188faf8750a21e5221281e0ddf639ae15bf9947d6942c84fc3c'
$url = 'https://huggingface.co/hmdlsk/Kandinsky-ImageSR-2.0-ComfyUI/resolve/fe751487978da1aa668da4e1e9a738174826e5cf/' + $name
$directory = [IO.Directory]::CreateDirectory($ModelDirectory).FullName
$target = Join-Path $directory $name
$partial = "$target.partial"
$lock = [IO.File]::Open("$target.lock", 'OpenOrCreate', 'ReadWrite', 'None')
try {
    if (Test-Path -LiteralPath $target) {
        if ((Get-ModelChecksum $target) -ne $expected) {
            throw "Existing file has an unexpected checksum. Inspect it before trying again: $target"
        }
    } else {
        if (!(Test-Path -LiteralPath $partial) -or (Get-Item -LiteralPath $partial).Length -lt 10250310160) {
            & curl.exe --fail --location --silent --show-error --retry 3 --continue-at - --output $partial $url
            if ($LASTEXITCODE -ne 0) { throw "Download interrupted. Run this script again to resume." }
        }
        if ((Get-ModelChecksum $partial) -ne $expected) {
            throw "Checksum mismatch. Inspect or remove the partial download: $partial"
        }
        [IO.File]::Move($partial, $target)
    }
    Write-Output "Verified $target"
} finally {
    $lock.Dispose()
}
