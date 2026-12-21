# Builds docs/report.pdf from docs/report.md.
#   pandoc: Markdown -> one HTML file with the figures and stylesheet embedded
#   Edge (headless, no window): HTML -> PDF, A4, page size and margins from report.css
# Run from anywhere:  powershell -File docs\build_report.ps1
$ErrorActionPreference = "Stop"
$docs = $PSScriptRoot
$html = Join-Path $env:TEMP "face-generation-report.html"
$pdf  = Join-Path $docs "report.pdf"
$edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

Push-Location $docs
try {
    pandoc report.md --standalone --embed-resources --css report.css --lua-filter captions.lua `
        --metadata pagetitle="Human Face Generation" -o $html
} finally { Pop-Location }

# A separate profile folder, so this works while Edge is open.
$profileDir = Join-Path $env:TEMP "face-generation-edge"
if (Test-Path $pdf) { Remove-Item $pdf }
Start-Process -FilePath $edge -Wait -WindowStyle Hidden -ArgumentList @(
    "--headless", "--disable-gpu", "--no-pdf-header-footer", "--user-data-dir=`"$profileDir`"",
    "--print-to-pdf=`"$pdf`"", "`"file:///$($html -replace '\\','/')`"")
if (-not (Test-Path $pdf)) { throw "PDF was not created" }
"saved $pdf  ($([math]::Round((Get-Item $pdf).Length / 1MB, 1)) MB)"
