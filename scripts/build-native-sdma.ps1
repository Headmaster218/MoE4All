param(
    [Parameter(Mandatory=$true)][string]$WkmiLibrary,
    [Parameter(Mandatory=$true)][string]$OutputDirectory,
    [Parameter(Mandatory=$true)][string]$WorkDirectory
)
$ErrorActionPreference='Stop'
$library=(Resolve-Path -LiteralPath $WkmiLibrary).Path
$destination=[IO.Path]::GetFullPath($OutputDirectory)
New-Item -ItemType Directory -Path $destination -Force | Out-Null
$scratch=[IO.Path]::GetFullPath($WorkDirectory)
New-Item -ItemType Directory -Path $scratch -Force | Out-Null
$source=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../crates/infr-vulkan/native/sdma')).Path
$vswhere=Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$installation=& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if ($LASTEXITCODE -ne 0 -or -not $installation) { throw 'MSVC x64 tools are required for the optional SDMA bridge' }
$compilerSetup=Join-Path $installation 'VC/Auxiliary/Build/vcvars64.bat'
$batch=Join-Path $scratch 'build-native-sdma.cmd'
$lines=@(
    '@echo off',
    ('call "'+$compilerSetup+'" >nul'),
    'if errorlevel 1 exit /b %errorlevel%',
    ('set "TEMP='+$scratch+'"'),
    ('set "TMP='+$scratch+'"'),
    ('cd /d "'+$scratch+'"'),
    ('cl.exe /nologo /utf-8 /std:c++17 /O2 /EHsc /MT /LD /Fo"'+$scratch+'/" /Fe"'+$destination+'/MoE4All.SDMA.dll" "'+$source+'/bridge.cpp" "'+$source+'/dxcore_shim.cpp" "'+$library+'" gdi32.lib advapi32.lib user32.lib /link /INCREMENTAL:NO'),
    'exit /b %errorlevel%'
)
[IO.File]::WriteAllLines($batch,$lines,[Text.Encoding]::ASCII)
& $env:ComSpec /d /c $batch
if ($LASTEXITCODE -ne 0) { throw ('Optional SDMA bridge build failed: '+$LASTEXITCODE) }
