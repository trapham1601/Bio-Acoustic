Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$rustDir = $PSScriptRoot
$manifest = Join-Path $rustDir 'Cargo.toml'
$built = Join-Path $rustDir 'target\release\bioacoustic-rust.exe'
$destination = Join-Path $rustDir 'bin\bioacoustic-rust.exe'

$cargoPath = ''
$cargoCommand = Get-Command cargo -ErrorAction SilentlyContinue
if ($null -ne $cargoCommand) {
    $cargoPath = $cargoCommand.Source
}
if ([string]::IsNullOrWhiteSpace($cargoPath)) {
    $userCargo = Join-Path $env:USERPROFILE '.cargo\bin\cargo.exe'
    if (Test-Path -LiteralPath $userCargo -PathType Leaf) {
        $cargoPath = $userCargo
    }
}
if ([string]::IsNullOrWhiteSpace($cargoPath)) {
    throw 'Rust 1.88+ and Cargo are required. Install the official Rust toolchain, then rerun this script.'
}

& $cargoPath build --release --locked --manifest-path $manifest
if ($LASTEXITCODE -ne 0) {
    throw "Cargo build failed with exit code $LASTEXITCODE."
}
if (-not (Test-Path -LiteralPath $built -PathType Leaf)) {
    throw "Cargo did not create the expected binary: $built"
}

[IO.Directory]::CreateDirectory((Split-Path -Parent $destination)) | Out-Null
if (Test-Path -LiteralPath $destination -PathType Leaf) {
    $archive = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'BIO-ACOUSTIC-ARCHIVE'
    $backupRoot = Join-Path $archive 'backups\windows-rust'
    [IO.Directory]::CreateDirectory($backupRoot) | Out-Null
    $backup = Join-Path $backupRoot ('bioacoustic-rust-{0}.exe' -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
    Copy-Item -LiteralPath $destination -Destination $backup
    Write-Output "Previous launcher binary backed up to $backup"
}
Copy-Item -LiteralPath $built -Destination $destination -Force
Write-Output "Updated launcher binary: $destination"
