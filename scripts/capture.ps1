# Record game traffic (UDP 7777 only) to captures\<name>.pcapng.
# Run from an elevated PowerShell. Start it BEFORE logging in to the game:
# the connection handshake is needed to decode everything after it.
#Requires -RunAsAdministrator
param([string]$Name = (Get-Date -Format 'yyyy-MM-dd-HHmm'))

$ErrorActionPreference = 'Stop'
$folder = Join-Path (Split-Path $PSScriptRoot) 'captures'
New-Item -ItemType Directory -Force $folder | Out-Null
$etl = Join-Path $folder "$Name.etl"
$out = Join-Path $folder "$Name.pcapng"
if (Test-Path $out) { throw "$out already exists" }

pktmon filter remove | Out-Null
pktmon filter add brawlin -t UDP -p 7777 | Out-Null
pktmon start --capture --comp nics --pkt-size 0 --file-name $etl
if ($LASTEXITCODE) { throw 'pktmon could not start' }
try {
    Write-Host "`nRecording. Play the game, quit to the menu, then press Ctrl+C."
    while ($true) { Start-Sleep 1 }
}
finally {
    pktmon stop | Out-Null
    pktmon filter remove | Out-Null
    pktmon etl2pcap $etl --out $out | Out-Null
    if (Test-Path $out) { Remove-Item $etl }
    [Console]::WriteLine("Saved $out")
}
