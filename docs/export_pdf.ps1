# Export the deck to PDF (and optional PNG previews) with PowerPoint.
#   powershell -ExecutionPolicy Bypass -File docs\export_pdf.ps1 [-PreviewDir <folder>]
param([string]$PreviewDir = "")
$deck = Join-Path $PSScriptRoot "HealLoop_Round2_TeamNexus.pptx"
$pdf  = Join-Path $PSScriptRoot "HealLoop_Round2_TeamNexus.pdf"
$pp = New-Object -ComObject PowerPoint.Application
try {
    $pres = $pp.Presentations.Open($deck, $true, $false, $false)   # read-only, no window
    $pres.SaveAs($pdf, 32)                                          # 32 = ppSaveAsPDF
    if ($PreviewDir) {
        New-Item -ItemType Directory -Force $PreviewDir | Out-Null
        $i = 1
        foreach ($s in $pres.Slides) { $s.Export((Join-Path $PreviewDir ("slide{0:D2}.png" -f $i)), "PNG", 1600, 900); $i++ }
    }
    $pres.Close()
} finally { $pp.Quit() }
"PDF: $pdf  ($([math]::Round((Get-Item $pdf).Length / 1MB, 2)) MB)"
