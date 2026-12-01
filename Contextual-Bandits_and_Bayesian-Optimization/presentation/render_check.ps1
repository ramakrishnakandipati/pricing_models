# Export every slide to PNG via PowerPoint COM for a visual check: powershell -File presentation/render_check.ps1
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$pptx = Join-Path $here "Hospitality_Online_Pricing_Engine.pptx"
$out = Join-Path $here "render"
New-Item -ItemType Directory -Force $out | Out-Null
$app = New-Object -ComObject PowerPoint.Application
$pres = $app.Presentations.Open($pptx, $true, $false, $false)
$pres.Export($out, "PNG", 1600, 900)
$pres.Close()
$app.Quit()
