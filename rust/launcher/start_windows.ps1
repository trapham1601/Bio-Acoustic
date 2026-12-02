[CmdletBinding(DefaultParameterSetName='Run')]
param(
    [Parameter(ParameterSetName='Check')][switch]$Check,
    [Parameter(ParameterSetName='CheckCamera')][switch]$CheckCamera,
    [Parameter(ParameterSetName='SelectCamera')][switch]$SelectCamera
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$sessionLog = $null
$logPath = $null
$exitPath = $null
$exitStatus = 1

function Write-SessionLine([string]$Line, [switch]$ErrorLine) {
    if ($null -ne $sessionLog) {
        $sessionLog.WriteLine($Line)
    }
    if ($ErrorLine) {
        [Console]::Error.WriteLine($Line)
    } else {
        [Console]::WriteLine($Line)
    }
}

function Invoke-SessionNative([string[]]$NativeArguments) {
    # Windows PowerShell 5.1 biểu diễn stderr được chuyển hướng từ chương trình gốc dưới dạng ErrorRecord.
    # Tiếp tục nhận cả hai luồng và dùng mã thoát của chương trình gốc.
    $ErrorActionPreference = 'Continue'
    $outputEncodingBefore = [Console]::OutputEncoding
    try {
        [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
        & $exe @NativeArguments 2>&1 | ForEach-Object {
            Write-SessionLine ([string]$_) -ErrorLine:($_ -is [System.Management.Automation.ErrorRecord])
        }
        return $LASTEXITCODE
    } finally {
        [Console]::OutputEncoding = $outputEncodingBefore
    }
}

try {
    $root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
    $exe = Join-Path $root 'rust\bin\bioacoustic-rust.exe'
    $target = Join-Path $root 'targets\BIO_ACOUSTIC_WINDOWS_DEV'
    $config = 'configs/windows_p10_balanced.json'
    $profileArgs = @('--project-root', $target, '--config', $config)

    if ($SelectCamera -and ($Check -or $CheckCamera)) {
        throw 'Không thể chọn camera đồng thời với chế độ chỉ kiểm tra.'
    }

    if (-not $Check) {
        $archive = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'BIO-ACOUSTIC\Archive'
        $runParent = Join-Path $archive 'sessions\windows-rust'
        [IO.Directory]::CreateDirectory($runParent) | Out-Null
        $runName = '{0}-{1}' -f (Get-Date -Format 'yyyyMMdd-HHmmss'), [guid]::NewGuid().ToString('N')
        $run = New-Item -ItemType Directory -Path (Join-Path $runParent $runName)
        $logPath = Join-Path $run.FullName 'console.log'
        $exitPath = Join-Path $run.FullName 'exit-code.txt'
        $sessionLog = [IO.StreamWriter]::new($logPath, $false, [Text.UTF8Encoding]::new($false))
        $sessionLog.AutoFlush = $true
        Write-SessionLine "Nhat ky phien: $logPath"
    }

    $requiredFiles = @($exe, (Join-Path $target $config))
    if (-not $CheckCamera) {
        $assets = Join-Path $root 'rust\runtime'
        $exports = Join-Path $assets 'windows_onnx'
        $runtime = Join-Path $target '.venv\Lib\site-packages\onnxruntime\capi'
        $cuda = Join-Path $target '.venv\Lib\site-packages\torch\lib'
        $ort = Join-Path $runtime 'onnxruntime.dll'
        $piper = Join-Path $assets 'piper\piper.exe'
        $requiredFiles += @(
            $ort
            (Join-Path $runtime 'onnxruntime_providers_cuda.dll')
            (Join-Path $runtime 'onnxruntime_providers_shared.dll')
            (Join-Path $cuda 'cudart64_12.dll')
            (Join-Path $cuda 'cudnn64_9.dll')
        )
        $env:Path = "$cuda;$runtime;$env:Path"
        $profileArgs += @('--ort-lib', $ort, '--windows-onnx-dir', $exports)
    }
    foreach ($file in $requiredFiles) {
        if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
        throw "Thiếu tệp bắt buộc: $file"
        }
    }

    if ($SelectCamera) {
        $python = Join-Path $target '.venv\Scripts\python.exe'
        if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
            throw "Thiếu môi trường Python để mở bộ chọn camera: $python"
        }
        $selectionPath = Join-Path $run.FullName 'selected-camera.json'
        Push-Location -LiteralPath $target
        try {
            & $python -X utf8 -B -m bioacoustic.live --config $config --select-camera --camera-selection-file $selectionPath --camera-probe-backend msmf
            $pickerExit = $LASTEXITCODE
        } finally {
            Pop-Location
        }
        if ($pickerExit -ne 0) {
            throw "Không thể chọn camera (mã lỗi $pickerExit)."
        }
        if (-not (Test-Path -LiteralPath $selectionPath -PathType Leaf)) {
            throw 'Bộ chọn camera không trả về thiết bị.'
        }
        $selection = Get-Content -LiteralPath $selectionPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $selectedProfile = Get-Content -LiteralPath (Join-Path $target $config) -Raw -Encoding UTF8 | ConvertFrom-Json
        $selectedProfile.camera.device = [uint32]$selection.device
        $selectedProfile.camera.backend = [string]$selection.backend
        $selectedProfile.camera.auto_recover = $false
        $selectedProfile.camera.fallback_devices = @()
        $selectionConfigPath = Join-Path $run.FullName 'selected-camera-config.json'
        $selectionConfigText = $selectedProfile | ConvertTo-Json -Depth 100
        [IO.File]::WriteAllText($selectionConfigPath, $selectionConfigText, [Text.UTF8Encoding]::new($false))
        $profileArgs[3] = $selectionConfigPath
    }

    if ($Check) {
        $json = & $exe @profileArgs check
        $status = $LASTEXITCODE
        if ($status -ne 0) { exit $status }
        $receipt = ($json -join "`n") | ConvertFrom-Json
        $json
        if ($receipt.asset_paths -ne 'PASS' -or -not $receipt.native_vision_supported) {
            exit 1
        }
        exit 0
    }

    if ($CheckCamera) {
        Write-SessionLine 'BIO-ACOUSTIC Rust | Kiểm tra camera'
        $runArgs = @('check-camera')
    } else {
        $capabilityText = & $exe @profileArgs run --help 2>&1 | Out-String
        if ($LASTEXITCODE -ne 0 -or $capabilityText -notmatch '(?m)^\s+--audio-events\s*$') {
            throw 'Tệp chạy Rust chưa có tính năng YAMNet dùng micrô. Chạy powershell -ExecutionPolicy Bypass -File .\rust\build_windows.ps1 để cập nhật tệp chạy.'
        }
        if ($capabilityText -notmatch '(?m)^\s+--preview\s*$') {
            throw 'Tệp chạy Rust chưa có cửa sổ xem camera. Chạy rust\build_windows.ps1 để cập nhật.'
        }
        $cues = Join-Path $run.FullName 'cues'
        $runArgs = @('run', '--camera', '--preview', '--seconds', '0', '--audio-device', 'default', '--cues-dir', $cues, '--audio-events')
        if (-not [string]::IsNullOrWhiteSpace($env:BIO_RUST_MIC_DEVICE)) {
            $runArgs += @('--audio-input-device', $env:BIO_RUST_MIC_DEVICE)
        }
        if (Test-Path -LiteralPath $piper -PathType Leaf) {
            $runArgs += @('--piper-exe', $piper)
        }
        Write-SessionLine 'BIO-ACOUSTIC Rust | Windows P10 CUDA | Ctrl+C de dung'
        Write-SessionLine 'Am thanh duoc phat qua thiet bi mac dinh cua Windows.'
        Write-SessionLine "Thu muc am thanh phien nay: $cues"
    }
    $exitStatus = Invoke-SessionNative ($profileArgs + $runArgs)
    if ($exitStatus -ne 0) {
        Write-SessionLine ('BIO-ACOUSTIC Rust dừng với mã {0} (0x{0:X8}). Xem nhật ký {1}' -f $exitStatus, $logPath) -ErrorLine
    }
} catch {
    Write-SessionLine $_.Exception.Message -ErrorLine
} finally {
    if ($null -ne $sessionLog) {
        $sessionLog.Dispose()
    }
    if ($null -ne $exitPath) {
        [IO.File]::WriteAllText($exitPath, "$exitStatus`r`n")
    }
}
exit $exitStatus
