param(
    [ValidateSet('channel_41','channel_42','channel_43','channel_44','channel_45','channel_46')]
    [string]$Channel = 'channel_41',
    [ValidateRange(1, 12)][int]$Throttle = 8,
    [ValidateRange(1, 10)][int]$Attempts = 3,
    [string]$Python = 'python'
)

$extractor = Join-Path $PSScriptRoot 'esa_extract.py'
$existing = Join-Path $PSScriptRoot "data/esa/$Channel.zip"
if (Test-Path -LiteralPath $existing) {
    & $Python -B $extractor --verify-existing --channel $Channel
    exit $LASTEXITCODE
}

$members = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'esa_members.json') -Raw | ConvertFrom-Json -AsHashtable
$archiveStart = [long]$members[$Channel].first
$archiveEnd = [long]$members[$Channel].last
$count = [Math]::Ceiling(($archiveEnd - $archiveStart + 1) / 2000000)
$partsDir = Join-Path $PSScriptRoot "data/esa/.download/$Channel"
New-Item -ItemType Directory -Path $partsDir -Force -ErrorAction Stop | Out-Null

# ZIP member ranges in the pinned Mission 1 v2 release.
0..($count - 1) | ForEach-Object -ThrottleLimit $Throttle -Parallel {
    $ErrorActionPreference = 'Continue'
    $PSNativeCommandUseErrorActionPreference = $false
    $index = $_
    $partStart = $using:archiveStart + $index * 2000000L
    $partEnd = [Math]::Min($partStart + 1999999L, $using:archiveEnd)
    $expected = $partEnd - $partStart + 1
    $destination = Join-Path $using:partsDir ('{0:D2}.part' -f $index)
    $temporary = "$destination.tmp"
    $endpoints = @(
        'https://zenodo.org/records/15237121/files/ESA-Mission1.zip?download=1',
        'https://zenodo.org/api/records/15237121/files/ESA-Mission1.zip/content'
    )
    for ($attempt = 1; $attempt -le $using:Attempts; $attempt++) {
        $offset = if (Test-Path -LiteralPath $destination) {
            (Get-Item -LiteralPath $destination).Length
        } else {
            0
        }
        if ($offset -eq $expected) { return }
        if ($offset -gt $expected) { throw "Unexpected part size for $destination" }
        if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary }
        $range = "$($partStart + $offset)-$partEnd"
        $url = $endpoints[($attempt - 1) % $endpoints.Count]
        & curl.exe -fsSL --connect-timeout 12 --max-time 55 -r $range -o $temporary $url 2>$null
        if (-not (Test-Path -LiteralPath $temporary)) { continue }
        $received = (Get-Item -LiteralPath $temporary).Length
        if ($received -le 0 -or $received -gt ($expected - $offset)) { continue }
        $target = [IO.File]::Open($destination, [IO.FileMode]::Append)
        try {
            $response = [IO.File]::OpenRead($temporary)
            try { $response.CopyTo($target) } finally { $response.Dispose() }
        } finally {
            $target.Dispose()
        }
        Remove-Item -LiteralPath $temporary
    }
}

& $Python -B $extractor --parts $partsDir --channel $Channel
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
