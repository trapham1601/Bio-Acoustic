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
    throw 'Cần Rust 1.88+ và Cargo. Hãy cài bộ công cụ Rust chính thức rồi chạy lại tập lệnh này.'
}

& $cargoPath build --release --locked --manifest-path $manifest
if ($LASTEXITCODE -ne 0) {
    throw "Cargo không thể biên dịch, mã thoát $LASTEXITCODE."
}
if (-not (Test-Path -LiteralPath $built -PathType Leaf)) {
    throw "Cargo không tạo được tệp chạy dự kiến: $built"
}

[IO.Directory]::CreateDirectory((Split-Path -Parent $destination)) | Out-Null
if (Test-Path -LiteralPath $destination -PathType Leaf) {
    $archive = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'BIO-ACOUSTIC\Archive'
    $backupRoot = Join-Path $archive 'backups\windows-rust'
    [IO.Directory]::CreateDirectory($backupRoot) | Out-Null
    $backup = Join-Path $backupRoot ('bioacoustic-rust-{0}.exe' -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
    Copy-Item -LiteralPath $destination -Destination $backup
    Write-Output "Đã sao lưu tệp chạy cũ của bộ mở đến $backup"
}
Copy-Item -LiteralPath $built -Destination $destination -Force
Write-Output "Đã cập nhật tệp chạy của bộ mở: $destination"
