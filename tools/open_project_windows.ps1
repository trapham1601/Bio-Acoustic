[CmdletBinding()]
param([switch]$Check)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()

$projectRoot = Split-Path -Parent $PSScriptRoot
$windowsTarget = Join-Path $projectRoot 'targets\BIO_ACOUSTIC_WINDOWS_DEV'
$windowsLauncher = Join-Path $windowsTarget 'START_WINDOWS.cmd'
$piTarget = Join-Path $projectRoot 'targets\BIO_ACOUSTIC_PI4_DEV'
$piSetup = Join-Path $piTarget 'scripts\setup_pi4.sh'
$piRustLauncher = Join-Path $piTarget '01_MO_RUST_PI4.sh'
$piLauncher = Join-Path $piTarget '00_MO_BIO_ACOUSTIC_PI4.desktop'
$piTerminalLauncher = Join-Path $piTarget '00_MO_PI4.sh'

$form = [System.Windows.Forms.Form]::new()
$form.Text = 'BIO-ACOUSTIC'
$form.Font = [System.Drawing.Font]::new('Segoe UI', 10)
$form.AutoScaleMode = [System.Windows.Forms.AutoScaleMode]::Font
$form.ClientSize = [System.Drawing.Size]::new(480, 247)
$form.StartPosition = [System.Windows.Forms.FormStartPosition]::CenterScreen
$form.FormBorderStyle = [System.Windows.Forms.FormBorderStyle]::FixedDialog
$form.MaximizeBox = $false
$form.BackColor = [System.Drawing.ColorTranslator]::FromHtml('#F4F7FC')
$form.ForeColor = [System.Drawing.ColorTranslator]::FromHtml('#162541')

$layout = [System.Windows.Forms.TableLayoutPanel]::new()
$layout.Dock = [System.Windows.Forms.DockStyle]::Fill
$layout.Padding = [System.Windows.Forms.Padding]::new(24, 18, 24, 18)
$layout.ColumnCount = 1
$layout.RowCount = 4
[void]$layout.ColumnStyles.Add([System.Windows.Forms.ColumnStyle]::new('Percent', 100))
foreach ($rowHeight in @(49, 55, 55)) {
    [void]$layout.RowStyles.Add([System.Windows.Forms.RowStyle]::new('Absolute', $rowHeight))
}
[void]$layout.RowStyles.Add([System.Windows.Forms.RowStyle]::new('Percent', 100))
$form.Controls.Add($layout)

$heading = [System.Windows.Forms.Label]::new()
$heading.Text = 'BIO-ACOUSTIC'
$heading.Font = [System.Drawing.Font]::new('Segoe UI Semibold', 18)
$heading.AutoSize = $true
$heading.Margin = [System.Windows.Forms.Padding]::new(0)
$layout.Controls.Add($heading, 0, 0)

$windowsButton = [System.Windows.Forms.Button]::new()
$windowsButton.Text = 'Mở bản Windows'
$windowsButton.Dock = [System.Windows.Forms.DockStyle]::Fill
$windowsButton.Margin = [System.Windows.Forms.Padding]::new(0, 0, 0, 10)
$windowsButton.FlatStyle = [System.Windows.Forms.FlatStyle]::Flat
$windowsButton.FlatAppearance.BorderSize = 0
$windowsButton.UseVisualStyleBackColor = $false
$windowsButton.BackColor = [System.Drawing.ColorTranslator]::FromHtml('#174FA3')
$windowsButton.ForeColor = [System.Drawing.Color]::White
$windowsButton.TabIndex = 0
$layout.Controls.Add($windowsButton, 0, 1)
$form.AcceptButton = $windowsButton

$piButton = [System.Windows.Forms.Button]::new()
$piButton.Text = 'Bộ cài Raspberry Pi 4 (Rust và Python)'
$piButton.Dock = [System.Windows.Forms.DockStyle]::Fill
$piButton.Margin = [System.Windows.Forms.Padding]::new(0, 0, 0, 10)
$piButton.FlatStyle = [System.Windows.Forms.FlatStyle]::Flat
$piButton.FlatAppearance.BorderColor = [System.Drawing.ColorTranslator]::FromHtml('#A9B9D1')
$piButton.UseVisualStyleBackColor = $false
$piButton.BackColor = [System.Drawing.Color]::White
$piButton.TabIndex = 1
$layout.Controls.Add($piButton, 0, 2)

$piNote = [System.Windows.Forms.Label]::new()
$piNote.Text = "Chép cả thư mục sang Pi 4.`nMở Terminal trên Pi và chạy bash 00_MO_PI4.sh."
$piNote.Dock = [System.Windows.Forms.DockStyle]::Fill
$piNote.Margin = [System.Windows.Forms.Padding]::new(0)
$piNote.ForeColor = [System.Drawing.ColorTranslator]::FromHtml('#354866')
$layout.Controls.Add($piNote, 0, 3)

$windowsButton.Add_Click({
    try {
        if (-not (Test-Path -LiteralPath $windowsLauncher -PathType Leaf)) {
            throw 'Thiếu tệp START_WINDOWS.cmd trong bản Windows của dự án.'
        }
        Start-Process -FilePath $windowsLauncher -WorkingDirectory $windowsTarget -WindowStyle Normal
        $form.Close()
    } catch {
        [void][System.Windows.Forms.MessageBox]::Show($form, $_.Exception.Message, $form.Text, 'OK', 'Error')
    }
})

$piButton.Add_Click({
    try {
        if (-not (Test-Path -LiteralPath $piSetup -PathType Leaf)) {
            throw 'Thiếu tệp scripts/setup_pi4.sh trong bản Pi 4 của dự án.'
        }
        Start-Process -FilePath explorer.exe -ArgumentList ('"{0}"' -f $piTarget) -WindowStyle Normal
    } catch {
        [void][System.Windows.Forms.MessageBox]::Show($form, $_.Exception.Message, $form.Text, 'OK', 'Error')
    }
})

try {
    if ($Check) {
        $form.PerformLayout()
        $buttons = @($layout.Controls | Where-Object { $_ -is [System.Windows.Forms.Button] })
        if ($buttons.Count -ne 2) {
            throw 'Expected exactly two launcher buttons.'
        }
        [pscustomobject]@{
            Status = 'PASS'
            Buttons = @($buttons | ForEach-Object { $_.Text })
            WindowsLauncher = (Resolve-Path -LiteralPath $windowsLauncher).Path
            PiFolder = (Resolve-Path -LiteralPath $piTarget).Path
            PiSetup = (Resolve-Path -LiteralPath $piSetup).Path
            PiRustLauncher = (Resolve-Path -LiteralPath $piRustLauncher).Path
            PiLauncher = (Resolve-Path -LiteralPath $piLauncher).Path
            PiTerminalLauncher = (Resolve-Path -LiteralPath $piTerminalLauncher).Path
        } | ConvertTo-Json -Compress
        return
    }
    [void]$form.ShowDialog()
} finally {
    $form.Dispose()
}
