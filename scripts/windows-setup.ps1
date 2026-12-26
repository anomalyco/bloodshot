#requires -Version 5.1
# Stage one x64 MSVC toolchain in target/win. See docs/setup.md for prerequisites.
# The compiler, sealed std store and read-only packages must be from compatible
# Blood revisions. No global tool or registry changes.
[CmdletBinding()]
param(
    [string]$FfmpegRoot = $env:FFMPEG_ROOT,
    [string]$ZlibRoot = $env:ZLIB_ROOT,
    [string]$BloodSource = $env:BLOOD_BIN,
    [string]$StdStore = $env:BLOOD_STD_STORE,
    [string]$Packages = '',
    [string]$WgpuVersion = 'v29.0.1.1',
    [switch]$SkipVerify
)

$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path (Join-Path $Root 'workspace.blood'))) {
    throw "windows-setup: $Root is not the bloodshot checkout (workspace.blood missing)"
}
$Win   = Join-Path $Root 'target\win'
$Bin   = Join-Path $Win 'bin'
$Inc   = Join-Path $Win 'include'
$Lib   = Join-Path $Win 'lib'
$Src   = Join-Path $Win 'src'
$Dl    = Join-Path $Win 'downloads'
$Store = Join-Path $Win 'std-store'

foreach ($d in @($Win, $Bin, $Inc, $Lib, $Src, $Dl, (Join-Path $Win 'share'))) {
    New-Item -ItemType Directory -Force -Path $d | Out-Null
}

function Step([string]$msg) { Write-Host "==> $msg" -ForegroundColor Cyan }
function Ok([string]$msg)   { Write-Host "    ok  $msg" -ForegroundColor Green }
function Warn([string]$msg) { Write-Host "    warn $msg" -ForegroundColor Yellow }

function Find-First([string[]]$candidates) {
    foreach ($c in $candidates) {
        if ([string]::IsNullOrWhiteSpace($c)) { continue }
        if (Test-Path -LiteralPath $c) { return (Resolve-Path -LiteralPath $c).Path }
        $cmd = Get-Command $c -ErrorAction SilentlyContinue
        if ($cmd) { return $cmd.Source }
    }
    return $null
}

function Copy-File([string]$from, [string]$to) {
    if (-not (Test-Path -LiteralPath $from)) { throw "windows-setup: missing source $from" }
    $f = (Resolve-Path -LiteralPath $from).Path
    if (Test-Path -LiteralPath $to) {
        $t = (Resolve-Path -LiteralPath $to).Path
        if ($f -eq $t) { return }
    }
    Copy-Item -LiteralPath $from -Destination $to -Force
}

function Copy-Dir([string]$from, [string]$to) {
    if (-not (Test-Path -LiteralPath $from)) { throw "windows-setup: missing source $from" }
    New-Item -ItemType Directory -Force -Path $to | Out-Null
    robocopy $from $to /E /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "windows-setup: robocopy failed for $from (exit $LASTEXITCODE)" }
}

# ---------------------------------------------------------------- clang + MSVC
Step 'Locating Clang, MSVC and the Windows SDK'
$clang = Find-First @(
    $env:BLOOD_CC, $env:CC,
    'C:\Program Files\LLVM\bin\clang.exe',
    'C:\Program Files (x86)\LLVM\bin\clang.exe'
)
if (-not $clang) {
    $vsClang = @()
    $vsClang += Get-ChildItem 'C:\Program Files\Microsoft Visual Studio\*\*\VC\Tools\Llvm\x64\bin\clang.exe' -ErrorAction SilentlyContinue
    $vsClang += Get-ChildItem 'C:\Program Files (x86)\Microsoft Visual Studio\*\*\VC\Tools\Llvm\x64\bin\clang.exe' -ErrorAction SilentlyContinue
    if ($vsClang) { $clang = $vsClang[0].FullName }
}
if (-not $clang) { $clang = Find-First @('clang.exe') }
if (-not $clang) { throw 'windows-setup: clang.exe not found (install LLVM 19+ or set BLOOD_CC)' }
$clangBin = Split-Path -Parent $clang
$verText = (& $clang --version 2>&1 | Out-String)
if ($verText -notmatch 'clang version (\d+)\.(\d+)') { throw "windows-setup: cannot read clang version: $verText" }
$clangMajor = [int]$Matches[1]
if ($clangMajor -lt 19) { throw "windows-setup: clang $clangMajor is too old (Blood needs 19+)" }
Ok "clang $clangMajor -> $clang"

$vswhere = Find-First @('C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe')
$vsRoot = $null
if ($vswhere) {
    $vsRoot = (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null | Select-Object -First 1)
}
if (-not $vsRoot) {
    $vsRoot = @(
        'C:\Program Files\Microsoft Visual Studio\2022\BuildTools',
        'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools',
        'C:\Program Files\Microsoft Visual Studio\2022\Community',
        'C:\Program Files\Microsoft Visual Studio\2022\Professional',
        'C:\Program Files\Microsoft Visual Studio\2022\Enterprise',
        'C:\Program Files\Microsoft Visual Studio\2026\BuildTools',
        'C:\Program Files (x86)\Microsoft Visual Studio\2026\BuildTools'
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $vsRoot) { throw 'windows-setup: Visual Studio C++ Build Tools not found' }
$msvcVers = Get-ChildItem (Join-Path $vsRoot 'VC\Tools\MSVC') -Directory -ErrorAction SilentlyContinue |
    Sort-Object { [version]($_.Name -replace '[^0-9.].*$','') } -Descending
if (-not $msvcVers) { throw "windows-setup: no MSVC toolset under $vsRoot\VC\Tools\MSVC" }
$msvcDir = $msvcVers[0].FullName
$msvcInc = Join-Path $msvcDir 'include'
$msvcLib = Join-Path $msvcDir 'lib\x64'
if (-not (Test-Path $msvcInc) -or -not (Test-Path $msvcLib)) { throw "windows-setup: MSVC x64 headers/libs missing under $msvcDir" }
Ok "MSVC $($msvcVers[0].Name) -> $msvcDir"

$sdkLibBase = 'C:\Program Files (x86)\Windows Kits\10\Lib'
$sdkIncBase = 'C:\Program Files (x86)\Windows Kits\10\Include'
$sdkVer = Get-ChildItem $sdkIncBase -Directory -ErrorAction SilentlyContinue |
    Where-Object { (Test-Path (Join-Path $_.FullName 'ucrt')) -and (Test-Path (Join-Path $sdkLibBase "$($_.Name)\um\x64")) } |
    Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
if (-not $sdkVer) { throw 'windows-setup: Windows 10/11 SDK headers/libs not found' }
$sdkv = $sdkVer.Name
$IncludeList = @(
    $Inc,
    $msvcInc,
    (Join-Path $sdkIncBase "$sdkv\ucrt"),
    (Join-Path $sdkIncBase "$sdkv\um"),
    (Join-Path $sdkIncBase "$sdkv\shared"),
    (Join-Path $sdkIncBase "$sdkv\winrt")
) -join ';'
$LibList = @(
    $Lib,
    $msvcLib,
    (Join-Path $sdkLibBase "$sdkv\ucrt\x64"),
    (Join-Path $sdkLibBase "$sdkv\um\x64")
) -join ';'
Ok "Windows SDK $sdkv -> $sdkIncBase\$sdkv"

# ----------------------------------------------------------------- wgpu-native
Step "Installing wgpu-native $WgpuVersion"
$wgpuZipName = "wgpu-windows-x86_64-msvc-release-$WgpuVersion.zip"
$wgpuZip = Join-Path $Dl $wgpuZipName
if (-not (Test-Path $wgpuZip)) {
    $url = "https://github.com/gfx-rs/wgpu-native/releases/download/$WgpuVersion/wgpu-windows-x86_64-msvc-release.zip"
    Write-Host "    downloading $url"
    & curl.exe -L --fail --retry 3 --silent --show-error -o $wgpuZip $url
    if ($LASTEXITCODE -ne 0) { throw "windows-setup: wgpu-native download failed ($LASTEXITCODE)" }
}
$wgpuX = Join-Path $Dl "wgpu-$WgpuVersion"
if (-not (Test-Path (Join-Path $wgpuX 'include\webgpu\webgpu.h'))) {
    if (Test-Path $wgpuX) { Remove-Item $wgpuX -Recurse -Force }
    Expand-Archive -LiteralPath $wgpuZip -DestinationPath $wgpuX -Force
}
New-Item -ItemType Directory -Force -Path (Join-Path $Inc 'webgpu') | Out-Null
Copy-File (Join-Path $wgpuX 'include\webgpu\webgpu.h') (Join-Path $Inc 'webgpu\webgpu.h')
Copy-File (Join-Path $wgpuX 'include\webgpu\wgpu.h')   (Join-Path $Inc 'webgpu\wgpu.h')
Copy-File (Join-Path $wgpuX 'lib\wgpu_native.dll.lib')  (Join-Path $Lib 'wgpu_native.lib')
Copy-File (Join-Path $wgpuX 'lib\wgpu_native.dll')      (Join-Path $Bin 'wgpu_native.dll')
$hdr = Get-Content (Join-Path $Inc 'webgpu\webgpu.h') -Raw
if ($hdr -notmatch 'wgpuCreateInstance') { throw 'windows-setup: webgpu.h does not look like a wgpu-native header' }
Ok "headers -> $Inc\webgpu, import lib -> $Lib\wgpu_native.lib, dll -> $Bin\wgpu_native.dll"

# --------------------------------------------------------------------- ffmpeg
Step 'Installing FFmpeg development libraries'
if (-not $FfmpegRoot) { throw 'windows-setup: no FFmpeg dev tree found (use -FfmpegRoot or set it up)' }
$ffInc = Join-Path $FfmpegRoot 'include'
$ffLib = Join-Path $FfmpegRoot 'lib'
foreach ($m in @('libavcodec','libavformat','libavutil','libswscale','libswresample','libavfilter','libavdevice')) {
    $s = Join-Path $ffInc $m
    if (Test-Path $s) { Copy-Dir $s (Join-Path $Inc $m) }
}
Get-ChildItem (Join-Path $ffLib '*.lib') -ErrorAction SilentlyContinue | ForEach-Object { Copy-Item $_.FullName $Lib -Force }
Get-ChildItem (Join-Path $ffLib '*.dll') -ErrorAction SilentlyContinue | ForEach-Object { Copy-Item $_.FullName $Bin -Force }
$ffBin = Join-Path $FfmpegRoot 'bin'
Get-ChildItem (Join-Path $ffBin '*.dll') -ErrorAction SilentlyContinue | ForEach-Object { Copy-File $_.FullName $Bin }
foreach ($e in @('ffmpeg.exe','ffprobe.exe')) {
    $exe = Find-First @((Join-Path $ffBin $e), (Join-Path $ffLib $e), $e)
    if (-not $exe) { throw "windows-setup: $e missing from FFmpeg prefix and PATH" }
    Copy-File $exe (Join-Path $Bin $e)
}
foreach ($n in @('avcodec.lib','avformat.lib','avutil.lib','swscale.lib')) {
    if (-not (Test-Path (Join-Path $Lib $n))) { throw "windows-setup: FFmpeg import library $n missing under $ffLib" }
}
Ok "FFmpeg dev tree $FfmpegRoot -> include/libav*, lib/av*.lib, bin/*.dll"

Step 'Installing zlib'
if (-not $ZlibRoot) { throw 'windows-setup: pass a zlib development prefix with -ZlibRoot' }
Copy-File (Join-Path $ZlibRoot 'include\zlib.h')  (Join-Path $Inc 'zlib.h')
Copy-File (Join-Path $ZlibRoot 'include\zconf.h') (Join-Path $Inc 'zconf.h')
$zlibLib = Find-First @((Join-Path $ZlibRoot 'lib\libz_st.lib'), (Join-Path $ZlibRoot 'lib\zlib.lib'), (Join-Path $ZlibRoot 'lib\zlibstatic.lib'))
Copy-File $zlibLib (Join-Path $Lib 'zlib.lib')
foreach ($zlibDllName in @('zlib.dll', 'zlib1.dll')) {
    $zlibDllPath = Join-Path $ZlibRoot "bin\$zlibDllName"
    if (Test-Path $zlibDllPath) { Copy-File $zlibDllPath (Join-Path $Bin $zlibDllName) }
}
# --------------------------------------------------------------------- blood
Step 'Installing the Blood compiler'
$bloodSrc = Find-First @($BloodSource, (Join-Path $Bin 'blood.exe'), 'blood.exe', 'blood-s53.exe')
if (-not $bloodSrc) { throw 'windows-setup: no Blood compiler (set -BloodSource or BLOOD_BIN)' }
Copy-File $bloodSrc (Join-Path $Bin 'blood.exe')
& (Join-Path $Bin 'blood.exe') --version 2>&1 | ForEach-Object { Write-Host "    $_" }
if ($LASTEXITCODE -ne 0) { throw 'windows-setup: blood.exe --version failed' }

# ------------------------------------------------------------ sealed std store
Step 'Installing the sealed Blood std store'
if (-not (Test-Path (Join-Path $Store 'sysroot.k2'))) {
    if (-not $StdStore) { throw 'windows-setup: pass a sealed std store with -StdStore' }
    Copy-Dir $StdStore $Store
}
if (-not (Test-Path (Join-Path $Store 'sysroot.k2'))) { throw "invalid store: $Store" }
foreach ($name in @('abi','ui','audio')) {
    $dst = Join-Path $Root "pkg\$name"
    if (-not (Test-Path $dst) -and $Packages) { Copy-Dir (Join-Path $Packages $name) $dst }
    if (-not (Test-Path (Join-Path $dst 'package.blood'))) {
        throw "windows-setup: missing pkg/$name; supply a synced package snapshot with -Packages"
    }
}
if (-not (Find-First @('glslc.exe', (Join-Path $Bin 'glslc.exe')))) {
    Warn 'Custom stamps require glslc.exe on PATH (Vulkan SDK or shaderc).'
}

# ---------------------------------------------------------------- env writers
Step 'Writing target/win/env.ps1 and target/win/env.sh'
$cxx = $clang -replace 'clang\.exe$', 'clang++.exe'
$ps1 = @"
# Generated by scripts/windows-setup.ps1. Re-run that script to refresh; do not edit.
# Usage: . .\target\win\env.ps1
`$BloodWin  = '$(Join-Path $Win '')'.TrimEnd('\')
`$BloodRoot = Split-Path -Parent (Split-Path -Parent `$PSScriptRoot)
if (`$env:PATH -notlike "*`$BloodWin\bin*") { `$env:PATH = "`$BloodWin\bin;$clangBin;" + `$env:PATH }
`$env:BLOOD_BIN          = "`$BloodWin\bin\blood.exe"
`$env:BLOOD_STD_STORE    = "`$BloodWin\std-store"
`$env:CC                 = '$clang'
`$env:CXX                = '$cxx'
`$env:INCLUDE            = '$IncludeList'
`$env:LIB                = '$LibList'
`$env:CPATH              = "`$BloodWin\include"
`$env:LIBRARY_PATH       = "`$BloodWin\lib"
`$env:WGPU_HOME          = `$BloodWin
`$env:BLOODSHOT_NATIVE_ROOT = `$BloodRoot
"@
[System.IO.File]::WriteAllText((Join-Path $Win 'env.ps1'), $ps1, (New-Object System.Text.UTF8Encoding($false)))

$cygpath = Find-First @('C:\Program Files\Git\usr\bin\cygpath.exe', 'cygpath.exe')
$posixClang = $clang
if ($cygpath) { $posixClang = (& $cygpath -u $clang 2>$null) }
$posixCxx = $posixClang -replace 'clang\.exe$', 'clang++.exe'
$posixClangDir = $posixClang -replace '/[^/]+$', ''
if (-not $posixClangDir) { $posixClangDir = Split-Path -Parent $clang }
$sh = @"
# Generated by scripts/windows-setup.ps1. Re-run that script to refresh; do not edit.
# Usage (Git Bash):  source target/win/env.sh
_blood_root="`$(cd "`$(dirname "`${BASH_SOURCE[0]}")/../.." && pwd)"
_blood_win="`$_blood_root/target/win"
_blood_win_w="`$(cygpath -w "`$_blood_win" 2>/dev/null || printf '%s' "`$_blood_win")"
case ":`$PATH:" in *":`${_blood_win}/bin:"*) ;; *) export PATH="`${_blood_win}/bin:${posixClangDir}:`$PATH" ;; esac
export BLOOD_BIN="`$_blood_win/bin/blood.exe"
export BLOOD_STD_STORE="`$_blood_win_w\\std-store"
export CC="$posixClang"
export CXX="$posixCxx"
export INCLUDE="$IncludeList"
export LIB="$LibList"
export CPATH="`$_blood_win_w\\include"
export LIBRARY_PATH="`$_blood_win_w\\lib"
export WGPU_HOME="`$_blood_win_w"
export BLOODSHOT_NATIVE_ROOT="`$(cygpath -w "`$_blood_root" 2>/dev/null || printf '%s' "`$_blood_root")"
"@
[System.IO.File]::WriteAllText((Join-Path $Win 'env.sh'), $sh.Replace("`r`n", "`n"), (New-Object System.Text.UTF8Encoding($false)))
Ok 'env.ps1, env.sh written'

# ------------------------------------------------------------------- verify
if (-not $SkipVerify) {
    Step 'Verifying the toolchain'
    $probe = Join-Path $Src 'deps_check.c'
    $probeSrc = @'
/* Generated by scripts/windows-setup.ps1: every target/win dependency must compile and link. */
#include <stdio.h>
#include <zlib.h>
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libswscale/swscale.h>
#include <webgpu/webgpu.h>

int main(void) {
    printf("zlib=%s\n", zlibVersion());
    printf("avcodec=%u avformat=%u avutil=%u swscale=%u\n",
           avcodec_version(), avformat_version(), avutil_version(), swscale_version());
    WGPUInstance instance = wgpuCreateInstance(NULL);
    if (instance == NULL) { printf("wgpu: instance failed\n"); return 1; }
    wgpuInstanceRelease(instance);
    printf("wgpu=ok\n");
    fflush(stdout);
    return 0;
}
'@
    Set-Content -LiteralPath $probe -Value $probeSrc -Encoding ASCII
    $probeExe = Join-Path $Src 'deps_check.exe'
    $env:INCLUDE = $IncludeList
    $env:LIB = $LibList
    $env:PATH = "$Bin;$clangBin;$env:PATH"
    & $clang --target=x86_64-pc-windows-msvc -std=c23 -O1 -fuse-ld=lld -fms-runtime-lib=dll `
        -I $Inc $probe -L $Lib -lwgpu_native -lzlib -lavcodec -lavformat -lavutil -lswscale -o $probeExe
    if ($LASTEXITCODE -ne 0) { throw 'windows-setup: dependency probe failed to compile/link' }
    $out = (& $probeExe 2>&1 | Out-String)
    if ($LASTEXITCODE -ne 0) { throw "windows-setup: dependency probe failed to run: $out" }
    Ok ($out.Trim() -replace "`r?`n", ' | ')

    $bv = (& (Join-Path $Bin 'blood.exe') --version 2>&1 | Out-String).Trim()
    Ok $bv


}

Step 'Environment ready'
Write-Host ''
Write-Host "  PowerShell : . $(Join-Path $Win 'env.ps1')"
Write-Host "  Git Bash   : source target/win/env.sh"
Write-Host "  then       : ./scripts/bloodshot help"
Write-Host ''
