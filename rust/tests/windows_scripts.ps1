#requires -Version 5.1
param([string]$SelectedConfig)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# Chạy bằng Windows PowerShell 5.1 để bắt lỗi giải mã tiếng Việt khi thiếu BOM.
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$failures = @()
foreach ($relative in @('rust\launcher\start_windows.ps1', 'rust\build_windows.ps1', 'tools\open_project_windows.ps1')) {
    $path = Join-Path $projectRoot $relative
    $tokens = $null
    $parseErrors = $null
    $ast = [System.Management.Automation.Language.Parser]::ParseFile($path, [ref]$tokens, [ref]$parseErrors)
    if ($parseErrors.Count -gt 0) {
        $failures += "$relative : $($parseErrors[0].Message)"
    } elseif ($ast.Extent.Text -cne [IO.File]::ReadAllText($path, [Text.Encoding]::UTF8)) {
        $failures += "$relative : PowerShell đọc sai mã hóa tiếng Việt."
    } else {
        Write-Output "PASS $relative"
    }
}
if ($failures.Count -gt 0) {
    throw ($failures -join [Environment]::NewLine)
}

if ($SelectedConfig) {
    $originalPath = Join-Path $projectRoot 'targets\BIO_ACOUSTIC_WINDOWS_DEV\configs\windows_p10_balanced.json'
    $original = Get-Content -LiteralPath $originalPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $selected = Get-Content -LiteralPath $SelectedConfig -Raw -Encoding UTF8 | ConvertFrom-Json
    $expected = $original.audio_events | ConvertTo-Json -Depth 100 -Compress
    $actual = $selected.audio_events | ConvertTo-Json -Depth 100 -Compress
    if ($actual -cne $expected) {
        throw 'Bộ chọn camera đã làm thay đổi cấu hình và câu tiếng Việt của YAMNet.'
    }
    Write-Output 'PASS camera-selection-preserves-audio-config'
}
