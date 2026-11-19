param(
    [string]$Package = $PSScriptRoot,
    [ValidateSet('all','hexagon','mixed','cpu')][string]$Mode = 'all',
    [ValidateRange(1,512)][int]$Rows = 1,
    [ValidateRange(1,10000)][int]$Repeat = 10,
    [string]$Model = ''
)
$ErrorActionPreference = 'Stop'
$adb = Get-Command adb.exe -ErrorAction SilentlyContinue
if ($adb) { $adbPath = $adb.Source }
elseif (Test-Path -LiteralPath 'D:\AIinfr\infr\local-work\build-cache\dependencies\android\platform-tools\adb.exe') {
    $adbPath = 'D:\AIinfr\infr\local-work\build-cache\dependencies\android\platform-tools\adb.exe'
} else { throw 'ADB not found. Install Android platform-tools or add adb.exe to PATH.' }
if (!(Test-Path -LiteralPath (Join-Path $Package 'manifest.json'))) { throw 'Select the prepared Android NPU package directory.' }
function Invoke-Adb {
    param([string[]]$NativeArgs, [string]$Failure)
    # PS 5.1 must not turn a successful native INFO/stderr line into a fatal exception.
    $ErrorActionPreference = 'Continue'
    & $adbPath @NativeArgs
    $code = $LASTEXITCODE
    if ($code -ne 0) { throw "$Failure (exit $code)" }
}
Invoke-Adb -NativeArgs @('get-state') -Failure 'Unlock the phone and authorize USB debugging, then retry.'
$remote = '/data/local/tmp/moe4all-npu-probe'
Invoke-Adb -NativeArgs @('shell','mkdir','-p',$remote) -Failure 'Cannot create phone probe directory.'
Invoke-Adb -NativeArgs @('push',(Join-Path $Package '.'),$remote) -Failure 'Probe transfer failed.'
Invoke-Adb -NativeArgs @('shell','chmod','+x',"$remote/npu-probe") -Failure 'Cannot set probe executable permission.'
# Only static mode/numeric values enter the remote shell. A model path is optional
# and single-quoted with POSIX shell escaping (including spaces/apostrophes).
if ($Mode -eq 'all') { $modes = @('hexagon','mixed') } else { $modes = @($Mode) }
foreach ($selectedMode in $modes) {
    $command = "sh $remote/run.sh --mode $selectedMode --rows $Rows --repeat $Repeat"
    if ($Model) {
        $escaped = $Model.Replace("'", "'" + '"' + "'" + '"' + "'")
        $command += " --model '$escaped'"
    }
    Invoke-Adb -NativeArgs @('shell',$command) -Failure 'NPU qualification failed. No CPU compute fallback was attempted.'
}
