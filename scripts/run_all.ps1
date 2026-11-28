# Full pipeline for Windows PowerShell, from raw RSNA data to figures.
# Usage (from the repo root, with the virtual environment active):
#   .\scripts\run_all.ps1 -RsnaDir .\rsna
#   .\scripts\run_all.ps1 -RsnaDir .\rsna -LungMax 1500     # CPU-only machines
param(
    [Parameter(Mandatory = $true)][string]$RsnaDir,
    [int]$LungMax = 0
)
$ErrorActionPreference = "Stop"
$Ckpt = "runs/densenet121/best.pt"
$Out = "reports/densenet121"

function Step([string]$Name, [scriptblock]$Cmd) {
    Write-Host "`n=== $Name ===" -ForegroundColor Cyan
    & $Cmd
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $Name" }
}

Step "Prepare RSNA"        { python scripts/prepare_rsna.py --rsna-dir $RsnaDir --out data/rsna256 }
Step "Prepare Kermany"     { python scripts/prepare_kermany.py --out data/kermany256 }
Step "Train"               { python -m explainmed.train --config configs/densenet121.yaml }
Step "Audit"               { python -m explainmed.audit --ckpt $Ckpt --out $Out --lung-max $LungMax }
Step "Shortcut probes"     { python -m explainmed.shortcuts --ckpt $Ckpt --audit $Out }
Step "Sanity check"        { python -m explainmed.sanity --ckpt $Ckpt --audit $Out }
Step "External validation" { python -m explainmed.external --ckpt $Ckpt --audit $Out --data data/kermany256 }
Step "Figures"             { python -m explainmed.figures --audit $Out --data data/rsna256 }
Step "Rating sheet"        { python -m explainmed.rater build --audit $Out --data data/rsna256 --n-per-outcome 50 }
Write-Host "`nDone. Results are in $Out" -ForegroundColor Green
