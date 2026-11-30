param(
    [Parameter(Mandatory=$true)][string]$Candidate,
    [Parameter(Mandatory=$true)][string]$OutputDirectory,
    [Parameter(Mandatory=$true)][string]$Label,
    [Parameter(Mandatory=$true)][string]$Opponent,
    [string]$Assets
)
$ErrorActionPreference = 'Stop'
$env:WSL_UTF8 = '1'
$project = 'F:\codex\bbox'
$candidatePath = (Resolve-Path -LiteralPath $Candidate).Path
$resultPath = [IO.Path]::GetFullPath($OutputDirectory)
$projectPrefix = $project + '\'
foreach ($targetPath in @($candidatePath, $resultPath)) {
    if (-not $targetPath.StartsWith($projectPrefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Expected a path inside $project"
    }
}
$reference = (Resolve-Path -LiteralPath $Opponent).Path
if (-not $reference.StartsWith($projectPrefix, [StringComparison]::OrdinalIgnoreCase)) { throw 'Opponent must be inside project' }
$opponentLinux = '/mnt/f/' + $reference.Substring(3).Replace('\','/')
$expectedReference = (Get-FileHash -LiteralPath $reference -Algorithm SHA256).Hash.ToLowerInvariant()
$expectedCandidate = (Get-FileHash -LiteralPath $candidatePath -Algorithm SHA256).Hash.ToLowerInvariant()
$assetArgs = @()
$assetIdentity = $null
if ($Assets) {
    $assetPath = (Resolve-Path -LiteralPath $Assets).Path
    if (-not $assetPath.StartsWith($projectPrefix, [StringComparison]::OrdinalIgnoreCase)) { throw 'Assets must be inside project' }
    $assetLinux = '/mnt/f/' + $assetPath.Substring(3).Replace('\','/')
    $assetManifest = Get-Content -LiteralPath (Join-Path $assetPath 'resources.json') -Raw | ConvertFrom-Json
    $assetIdentity = @{
        path = $assetPath
        custom_initial_state = $true
        initial_sha256 = (Get-FileHash -LiteralPath (Join-Path $assetPath $assetManifest.initial_state) -Algorithm SHA256).Hash.ToLowerInvariant()
    }
    $assetArgs = @('--mount',"type=bind,src=$assetLinux,dst=/custom-assets,readonly",'--env','HOLOBOXING_ASSETS=/custom-assets')
}
foreach ($side in @('red','blue')) {
    $casePath = Join-Path $resultPath "after-$side"
    if (Test-Path -LiteralPath $casePath) {
        throw "Use an unused result directory: $casePath"
    }
}
New-Item -ItemType Directory -Path $resultPath -Force | Out-Null
$root = '/mnt/f/codex/bbox'
$python = '/home/xsm/holoboxing-sim/local-smoke/venv/bin/python'
$work = "$root/work/defense-training"
$candidateLinux = '/mnt/f/' + $candidatePath.Substring(3).Replace('\','/')
$outputLinux = '/mnt/f/' + $resultPath.Substring(3).Replace('\','/')
$image = 'horizonrobotics/holomotion@sha256:39015e221bdca855897ba77c5ddea28b76b91f538117cbc892ad9575aa3dcd51'
$allocator = 'glibc.malloc.arena_max=2:glibc.malloc.mmap_threshold=131072:glibc.malloc.trim_threshold=131072'
$runtimePath = 'PATH=/usr/lib/wsl/lib:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin'
@{
    candidate = $candidatePath
    candidate_sha256 = $expectedCandidate
    reference = $reference
    custom_assets = $assetIdentity
    reference_sha256 = $expectedReference
    image = $image
    cases = @('after-red','after-blue')
    match_duration_s = 60
} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $resultPath 'evaluation.json') -Encoding utf8
foreach ($side in @('red','blue')) {
    if ((Get-FileHash -LiteralPath $candidatePath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedCandidate -or
        (Get-FileHash -LiteralPath $reference -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedReference) {
        throw 'Policy changed after evaluation was declared'
    }
    $dockerArgs = @(
        'run','--rm','--pull','never','--read-only','--tmpfs','/tmp:rw,exec',
        '--user','0:0','--network','none','--gpus','device=0'
    ) + $assetArgs + @(
        '--env',"GLIBC_TUNABLES=$allocator",'--env','WARP_CACHE_PATH=/warp-cache',
        '--mount',"type=bind,src=$work/eval-warp-cache,dst=/warp-cache",
        '--mount',"type=bind,src=$work/eval-cache,dst=/eval-cache,readonly",
        '--mount',"type=bind,src=$root/scripts/reengagement/eval_with_cache.py,dst=/eval_with_cache.py,readonly",
        '--mount',"type=bind,src=$candidateLinux,dst=/inputs/defense.onnx,readonly",
        '--mount',"type=bind,src=$opponentLinux,dst=/inputs/opponent.onnx,readonly",
        '--mount',"type=bind,src=$outputLinux,dst=/results",
        '--entrypoint','python',$image,'-B','-u','/eval_with_cache.py',"after-$side"
    )
    wsl.exe -d Ubuntu-24.04 -u root --exec /usr/bin/env $runtimePath $python -B -u "$root/work/local-smoke/monitor.py" "$Label-$side" /usr/bin/docker @dockerArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
