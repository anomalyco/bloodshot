#requires -Version 5.1
# Stage one x64 MSVC toolchain in target/win. See docs/setup.md for prerequisites.
# Downloads and SHA-256-verifies pinned Blood, pkg/, wgpu-native, FFmpeg, and zlib
# archives unless overridden with local prefixes. Compatible with PowerShell 5.1
# and PowerShell 7. Makes no global tool, registry, or user PATH changes.
[CmdletBinding()]
param(
    [string]$FfmpegRoot = $env:FFMPEG_ROOT,
    [ValidateSet('gpl', 'lgpl')]
    [string]$FfmpegLicense = 'gpl',
    [string]$ZlibRoot = $env:ZLIB_ROOT,
    [string]$MsvcDir = $env:VCToolsInstallDir,
    [string]$WindowsSdkDir = $env:WindowsSdkDir,
    [string]$WindowsSdkVersion = $env:WindowsSDKVersion,
    [string]$BloodSource = $env:BLOOD_BIN,
    [string]$StdStore = $env:BLOOD_STD_STORE,
    [string]$Packages = '',
    [string]$WgpuVersion = 'v29.0.1.1',
    [string]$WgpuSha256 = '',
    [switch]$NoPkg,
    [switch]$Force,
    [switch]$SkipVerify
)

$ErrorActionPreference = 'Stop'
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)

$Root = Split-Path -Parent $PSScriptRoot
$WorkspaceFile = Join-Path $Root 'workspace.blood'
if (-not (Test-Path -LiteralPath $WorkspaceFile)) {
    throw "windows-setup: $Root is not the bloodshot checkout (workspace.blood missing)"
}

# Pinned upstream artifacts. Keep Blood source SHA-256 in sync with
# EXPECTED_SRC_SHA256 in scripts/install-toolchain.sh and bloodPkg.source.sha256 in thorn.js.
$BloodVersion   = '0.0.30'
$BloodShaFile   = Join-Path $Root 'scripts\BLOOD_SHA'
if (-not (Test-Path -LiteralPath $BloodShaFile)) {
    throw "windows-setup: missing $BloodShaFile"
}
$BloodSha = ([System.IO.File]::ReadAllText($BloodShaFile, $Utf8NoBom)).Trim()
if ($BloodSha -notmatch '^[0-9a-f]{40}$') {
    throw "windows-setup: invalid commit SHA in scripts/BLOOD_SHA: '$BloodSha'"
}
$BloodSha9      = $BloodSha.Substring(0, 9)
$BloodRepo      = if ([string]::IsNullOrWhiteSpace($env:BLOODSHOT_TOOLCHAIN_REPO)) { 'anomalyco/blood' } else { $env:BLOODSHOT_TOOLCHAIN_REPO.Trim() }
$BloodZipName   = "blood-$BloodVersion-windows-x86_64.zip"
$BloodZipSha256 = 'cd2afe5aeeb4a63d72cf7800b27bb349a99b069ddbae7592852778dbf9fddbec'
$BloodSrcSha256 = '39f95ef60700209a4df1aeeafbdec9ff245df5aa92a552646ff920bee9222ed2'

$PinnedWgpuVersion = 'v29.0.1.1'
$PinnedWgpuSha256  = '7e67d7445c42aeb85e30f88930fd8d7d83ee769e3390aeb1ada75ebf3cf78132'
if ([string]::IsNullOrWhiteSpace($WgpuSha256)) {
    if ($WgpuVersion -eq $PinnedWgpuVersion) {
        $WgpuSha256 = $PinnedWgpuSha256
    } else {
        throw "windows-setup: pass -WgpuSha256 when overriding -WgpuVersion ($WgpuVersion)"
    }
}

$FfmpegTag = 'autobuild-2026-11-30-12-45'
$FfmpegSpecs = @{
    'gpl' = @{
        Name   = 'ffmpeg-n8.1.3-1018-g945159fc5b-win64-gpl-shared-8.1'
        Sha256 = 'c857d67074b27ebbe31f22aaffea840dbf471d199c141b7fa89f1f18c28c4022'
    }
    'lgpl' = @{
        Name   = 'ffmpeg-n8.1.3-1018-g945159fc5b-win64-lgpl-shared-8.1'
        Sha256 = 'ee25bbe9f737686b2184ff119cada3f3db3371e73d9a5839c63feaee84537d4e'
    }
}

$ZlibVersion = '1.3.2'
$ZlibSha256  = 'bb329a0a2cd0274d05519d61c667c062e06990d72e125ee2dfa8de64f0119d16'
$ZlibSources = @(
    'adler32.c', 'compress.c', 'crc32.c', 'deflate.c', 'gzclose.c',
    'gzlib.c', 'gzread.c', 'gzwrite.c', 'infback.c', 'inffast.c',
    'inflate.c', 'inftrees.c', 'trees.c', 'uncompr.c', 'zutil.c'
)

$Win   = Join-Path $Root 'target\win'
$Bin   = Join-Path $Win 'bin'
$Inc   = Join-Path $Win 'include'
$Lib   = Join-Path $Win 'lib'
$Src   = Join-Path $Win 'src'
$Dl    = Join-Path $Win 'downloads'
$Share = Join-Path $Win 'share'
$Store = Join-Path $Win 'std-store'
$TcDir = Join-Path $Root ".toolchain\blood-$BloodVersion-$BloodSha9"

function Test-ReparsePoint([string]$path) {
    if (-not (Test-Path -LiteralPath $path)) { return $false }
    $item = Get-Item -LiteralPath $path -Force
    return (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)
}

foreach ($dir in @((Join-Path $Root 'target'), $Win, $Dl, $Bin, $Store)) {
    if (Test-ReparsePoint $dir) { throw "windows-setup: refusing to stage Blood through junction or symlink $dir" }
}

foreach ($d in @($Win, $Bin, $Inc, $Lib, $Src, $Dl, $Share)) {
    New-Item -ItemType Directory -Force -Path $d | Out-Null
}

function Step([string]$msg) { Write-Host "==> $msg" -ForegroundColor Cyan }
function Ok([string]$msg)   { Write-Host "    ok   $msg" -ForegroundColor Green }
function Warn([string]$msg) { Write-Host "    warn $msg" -ForegroundColor Yellow }

function Find-First([string[]]$candidates) {
    foreach ($c in $candidates) {
        if ([string]::IsNullOrWhiteSpace($c)) { continue }
        if (Test-Path -LiteralPath $c) { return (Resolve-Path -LiteralPath $c).Path }
        $cmd = Get-Command $c -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($cmd) { return $cmd.Source }
    }
    return $null
}

# PowerShell 5.1 turns redirected native stderr (2>&1 / 2>$null) into a terminating
# RemoteException when $ErrorActionPreference is 'Stop', even on exit code 0.
function Invoke-NativeCapture([string]$exe, [string[]]$arguments = @()) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $raw = @(& $exe @arguments 2>&1)
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prev
    }
    $lines = New-Object System.Collections.Generic.List[string]
    foreach ($item in $raw) {
        if ($item -is [System.Management.Automation.ErrorRecord]) {
            $lines.Add($item.Exception.Message)
        } else {
            $lines.Add([string]$item)
        }
    }
    return @{
        ExitCode = $code
        Lines    = $lines.ToArray()
        Text     = ($lines -join "`n")
    }
}

function Invoke-NativeQuiet([string]$exe, [string[]]$arguments = @()) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $raw = @(& $exe @arguments 2>$null)
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prev
    }
    $lines = New-Object System.Collections.Generic.List[string]
    foreach ($item in $raw) { $lines.Add([string]$item) }
    return @{
        ExitCode = $code
        Lines    = $lines.ToArray()
        Text     = ($lines -join "`n")
    }
}
$cygpathCandidates = @(
    'C:\Program Files\Git\usr\bin\cygpath.exe',
    'C:\Program Files (x86)\Git\usr\bin\cygpath.exe'
)
if ($env:ProgramFiles) { $cygpathCandidates += (Join-Path $env:ProgramFiles 'Git\usr\bin\cygpath.exe') }
if (${env:ProgramFiles(x86)}) { $cygpathCandidates += (Join-Path ${env:ProgramFiles(x86)} 'Git\usr\bin\cygpath.exe') }
if ($env:LOCALAPPDATA) { $cygpathCandidates += (Join-Path $env:LOCALAPPDATA 'Programs\Git\usr\bin\cygpath.exe') }
$cygpathCandidates += 'cygpath.exe'
$Cygpath = Find-First $cygpathCandidates

function ConvertTo-NativePath([string]$p) {
    if ([string]::IsNullOrWhiteSpace($p)) { return '' }
    if ((Test-Path -LiteralPath $p) -or -not $p.StartsWith('/')) { return $p }
    if ($Cygpath) {
        $res = Invoke-NativeQuiet $Cygpath @('-w', $p)
        $converted = $res.Text.Trim()
        if ($res.ExitCode -eq 0 -and -not [string]::IsNullOrWhiteSpace($converted)) {
            return $converted
        }
    }
    return $p
}

function ConvertTo-PosixPath([string]$p) {
    if ([string]::IsNullOrWhiteSpace($p)) { return '' }
    if ($Cygpath) {
        $res = Invoke-NativeQuiet $Cygpath @('-u', $p)
        $converted = $res.Text.Trim()
        if ($res.ExitCode -eq 0 -and -not [string]::IsNullOrWhiteSpace($converted)) {
            return $converted
        }
    }
    # Without cygpath, rewrite C:/... to /c/... so env.sh PATH never splits on ':'.
    $slash = $p.Replace('\', '/')
    if ($slash -match '^([A-Za-z]):(.*)$') {
        return '/' + $Matches[1].ToLowerInvariant() + $Matches[2]
    }
    return $slash
}

$TarExe = Join-Path $env:SystemRoot 'System32\tar.exe'
if (-not (Test-Path -LiteralPath $TarExe)) {
    throw "windows-setup: missing $TarExe (required to extract .zip and .tar.gz archives)"
}
$CurlExe = Find-First @((Join-Path $env:SystemRoot 'System32\curl.exe'), 'curl.exe')
if (-not $CurlExe) {
    throw 'windows-setup: curl.exe not found'
}

function Quote-Ps([string]$s) {
    return "'" + $s.Replace("'", "''") + "'"
}

function Quote-Sh([string]$s) {
    return "'" + $s.Replace("'", "'\''") + "'"
}

function Write-Utf8Lf([string]$path, [string]$content) {
    $normalized = $content.Replace("`r`n", "`n")
    if (-not $normalized.EndsWith("`n")) { $normalized += "`n" }
    [System.IO.File]::WriteAllText($path, $normalized, $Utf8NoBom)
}

function Set-OrRemoveEnv([string]$name, [string]$value, [bool]$wasSet) {
    $envPath = "Env:$name"
    if ($wasSet) {
        Set-Item -Path $envPath -Value $value
    } elseif (Test-Path -LiteralPath $envPath) {
        Remove-Item -LiteralPath $envPath -ErrorAction SilentlyContinue
    }
}

function Get-Sha256Hex([string]$path) {
    return (Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash.ToLowerInvariant()
}

function Assert-Sha256([string]$path, [string]$expected, [string]$label, [string]$hint = '') {
    $want = $expected.Trim().ToLowerInvariant()
    if ($want -notmatch '^[0-9a-f]{64}$') {
        throw "windows-setup: invalid expected SHA-256 for ${label}: '$expected'"
    }
    $got = Get-Sha256Hex $path
    if ($got -ne $want) {
        $suffix = if ([string]::IsNullOrWhiteSpace($hint)) { '' } else { " ($hint)" }
        throw "windows-setup: SHA-256 mismatch for $label ($path): expected $want, got $got$suffix"
    }
}

function Get-VerifiedArchive([string]$url, [string]$dest, [string]$sha256, [string]$label, [string]$ghTag = '', [string]$ghPattern = '', [string]$hint = '') {
    if (-not (Test-Path -LiteralPath $dest)) {
        $part = "$dest.part.$PID"
        if (Test-Path -LiteralPath $part) { Remove-Item -LiteralPath $part -Force }
        Write-Host "    downloading $url"
        $ok = $false
        & $CurlExe -fsSL --proto '=https' --tlsv1.2 --retry 3 -o $part $url
        if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $part)) {
            $ok = $true
        } else {
            if (Test-Path -LiteralPath $part) { Remove-Item -LiteralPath $part -Force }
            if ($ghTag -and $ghPattern) {
                $gh = Find-First @('gh.exe', 'gh')
                if ($gh) {
                    $ghDir = "$dest.gh.$PID"
                    New-Item -ItemType Directory -Force -Path $ghDir | Out-Null
                    try {
                        & $gh release download $ghTag -R $BloodRepo -p $ghPattern -D $ghDir
                        $ghFile = Join-Path $ghDir $ghPattern
                        if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $ghFile)) {
                            Move-Item -LiteralPath $ghFile -Destination $part -Force
                            $ok = $true
                        }
                    } finally {
                        if (Test-Path -LiteralPath $ghDir) { Remove-Item -LiteralPath $ghDir -Recurse -Force }
                    }
                }
            }
        }
        if (-not $ok) {
            throw "windows-setup: failed to download $label from $url"
        }
        try {
            Assert-Sha256 $part $sha256 $label $hint
        } catch {
            Remove-Item -LiteralPath $part -Force -ErrorAction SilentlyContinue
            throw
        }
        Move-Item -LiteralPath $part -Destination $dest -Force
    } else {
        Assert-Sha256 $dest $sha256 $label $hint
    }
}

function Expand-WithTar([string]$archive, [string]$destDir, [string[]]$members = @()) {
    if (Test-Path -LiteralPath $destDir) { Remove-Item -LiteralPath $destDir -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $destDir | Out-Null
    Invoke-TarExtract $archive $destDir $members
}

function Invoke-TarExtract([string]$archive, [string]$destDir, [string[]]$members = @()) {
    $argsList = @('-xf', $archive, '-C', $destDir)
    if ($members -and $members.Count -gt 0) {
        $argsList += $members
    }
    & $TarExe @argsList
    if ($LASTEXITCODE -ne 0) {
        throw "windows-setup: tar.exe failed to extract $archive (exit $LASTEXITCODE)"
    }
}

function Copy-File([string]$from, [string]$to) {
    if ([string]::IsNullOrWhiteSpace($from)) { throw "windows-setup: missing source path for $to" }
    if (-not (Test-Path -LiteralPath $from)) { throw "windows-setup: missing source $from" }
    $f = (Resolve-Path -LiteralPath $from).Path
    if (Test-Path -LiteralPath $to) {
        $t = (Resolve-Path -LiteralPath $to).Path
        if ($f -ieq $t) { return }
    }
    Copy-Item -LiteralPath $from -Destination $to -Force
}

function Copy-Dir([string]$from, [string]$to, [string[]]$extraArgs = @()) {
    if ([string]::IsNullOrWhiteSpace($from) -or -not (Test-Path -LiteralPath $from)) {
        throw "windows-setup: missing source directory $from"
    }
    New-Item -ItemType Directory -Force -Path $to | Out-Null
    $rcArgs = @($from, $to, '/E', '/XJ', '/NFL', '/NDL', '/NJH', '/NJS', '/NP')
    if ($extraArgs -and $extraArgs.Count -gt 0) { $rcArgs += $extraArgs }
    & robocopy.exe @rcArgs | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "windows-setup: robocopy failed for $from (exit $LASTEXITCODE)" }
}

function Read-WorkspacePackages {
    $text = [System.IO.File]::ReadAllText($WorkspaceFile, $Utf8NoBom)
    $members = New-Object System.Collections.Generic.List[string]
    $topDirs = New-Object System.Collections.Generic.List[string]
    foreach ($m in [regex]::Matches($text, '"pkg/([a-z0-9_/]+)"')) {
        $rel = $m.Groups[1].Value
        if (-not $members.Contains($rel)) { $members.Add($rel) }
        $top = ($rel -split '/')[0]
        if (-not $topDirs.Contains($top)) { $topDirs.Add($top) }
    }
    if ($members.Count -eq 0 -or $topDirs.Count -eq 0) {
        throw "windows-setup: no pkg/* members found in $WorkspaceFile"
    }
    return @{
        Members = $members.ToArray()
        TopDirs = $topDirs.ToArray()
    }
}

$WsPkg = Read-WorkspacePackages
$PkgMembers = $WsPkg.Members
$PkgTopDirs = $WsPkg.TopDirs
$PkgRequiredHeaders = @(
    'ui_host_table.h',
    'mac\shaders_msl.h',
    'mac\ui_abi.h',
    'mac\ui_types.h',
    'linux\ui_linux.h',
    'win\dwrite_c.h',
    'win\ui_win.h'
)
$PkgUnusedDirs = @(
    'abi\export_tests',
    'image\cabi',
    'math\tex',
    'ui\android',
    'ui\app',
    'ui\desktop',
    'ui\examples',
    'ui\inbox',
    'ui\ios',
    'ui\terminal',
    'ui\web'
)

function Test-ValidPkgDir([string]$pkgDir) {
    if (-not (Test-Path -LiteralPath $pkgDir -PathType Container)) { return $false }
    if (Test-ReparsePoint $pkgDir) { return $false }
    foreach ($d in $PkgTopDirs) {
        $dp = Join-Path $pkgDir $d
        if (-not (Test-Path -LiteralPath $dp -PathType Container)) { return $false }
        if (Test-ReparsePoint $dp) { return $false }
    }
    foreach ($m in $PkgMembers) {
        $mp = Join-Path $pkgDir ($m.Replace('/', '\'))
        if (-not (Test-Path -LiteralPath $mp -PathType Container)) { return $false }
        if (Test-ReparsePoint $mp) { return $false }
        $mf = Join-Path $mp 'package.blood'
        if (-not (Test-Path -LiteralPath $mf -PathType Leaf)) { return $false }
        if ((Get-Item -LiteralPath $mf -Force).Length -le 0) { return $false }
    }
    $uiDir = Join-Path $pkgDir 'ui'
    foreach ($h in $PkgRequiredHeaders) {
        $hp = Join-Path $uiDir $h
        if (-not (Test-Path -LiteralPath $hp -PathType Leaf)) { return $false }
        if ((Get-Item -LiteralPath $hp -Force).Length -le 0) { return $false }
    }
    return $true
}

function Stage-PkgSnapshot([string]$srcPkg, [string]$dstPkg) {
    if (Test-Path -LiteralPath $dstPkg) { Remove-Item -LiteralPath $dstPkg -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $dstPkg | Out-Null
    foreach ($d in $PkgTopDirs) {
        $sd = Join-Path $srcPkg $d
        if (-not (Test-Path -LiteralPath $sd -PathType Container)) {
            throw "windows-setup: package source is missing $d ($sd)"
        }
        Copy-Dir $sd (Join-Path $dstPkg $d) @('/XD', 'tests', '/XF', '*_tests.blood')
    }
    foreach ($u in $PkgUnusedDirs) {
        $up = Join-Path $dstPkg $u
        if (Test-Path -LiteralPath $up) { Remove-Item -LiteralPath $up -Recurse -Force }
    }
    # Match scripts/install-toolchain.sh: strip upstream test batches and test_deps.
    foreach ($m in $PkgMembers) {
        $mf = Join-Path (Join-Path $dstPkg ($m.Replace('/', '\'))) 'package.blood'
        if (-not (Test-Path -LiteralPath $mf -PathType Leaf)) {
            throw "windows-setup: staged package missing manifest $mf"
        }
        $item = Get-Item -LiteralPath $mf -Force
        if ($item.IsReadOnly) { $item.IsReadOnly = $false }
        $raw = [System.IO.File]::ReadAllText($mf, $Utf8NoBom)
        $hadNl = $raw.EndsWith("`n")
        $lines = @($raw -split "`r?`n")
        if ($hadNl -and $lines.Count -gt 0 -and $lines[$lines.Count - 1] -eq '') {
            if ($lines.Count -eq 1) { $lines = @() } else { $lines = $lines[0..($lines.Count - 2)] }
        }
        $outLines = New-Object System.Collections.Generic.List[string]
        foreach ($line in $lines) {
            $trimmed = $line.TrimStart()
            if ($trimmed.StartsWith('Batch { name: "tests"')) { continue }
            if ($trimmed.StartsWith('test_deps:')) { continue }
            $clean = [regex]::Replace($line, '"[^"]*_tests\.blood",?[ \t]*', '')
            $clean = [regex]::Replace($clean, ',[ \t]*\]', ']')
            $clean = [regex]::Replace($clean, ',[ \t]*exclude:[ \t]*\[[ \t]*\]', '')
            $outLines.Add($clean)
        }
        [System.IO.File]::WriteAllText($mf, (($outLines -join "`n") + "`n"), $Utf8NoBom)
    }
    if (-not (Test-ValidPkgDir $dstPkg)) {
        throw "windows-setup: staged pkg/ snapshot failed validation ($($PkgTopDirs.Count) dirs, $($PkgMembers.Count) members)"
    }
}

# Normalize any MSYS POSIX paths passed in from Git Bash.
$FfmpegRoot  = ConvertTo-NativePath $FfmpegRoot
$ZlibRoot      = ConvertTo-NativePath $ZlibRoot
$MsvcDir       = ConvertTo-NativePath $MsvcDir
$WindowsSdkDir = ConvertTo-NativePath $WindowsSdkDir
$BloodSource   = ConvertTo-NativePath $BloodSource
$StdStore    = ConvertTo-NativePath $StdStore
$Packages    = ConvertTo-NativePath $Packages

# ---------------------------------------------------------------- clang + MSVC
Step 'Locating Clang, MSVC and the Windows SDK'
$clang = Find-First @(
    (ConvertTo-NativePath $env:BLOOD_CC),
    (ConvertTo-NativePath $env:CC),
    'C:\Program Files\LLVM\bin\clang.exe',
    'C:\Program Files (x86)\LLVM\bin\clang.exe'
)
if (-not $clang) {
    $vsClang = @()
    $vsClang += @(Get-ChildItem 'C:\Program Files\Microsoft Visual Studio\*\*\VC\Tools\Llvm\x64\bin\clang.exe' -ErrorAction SilentlyContinue)
    $vsClang += @(Get-ChildItem 'C:\Program Files (x86)\Microsoft Visual Studio\*\*\VC\Tools\Llvm\x64\bin\clang.exe' -ErrorAction SilentlyContinue)
    if ($vsClang.Count -gt 0) { $clang = $vsClang[0].FullName }
}
if (-not $clang) { $clang = Find-First @('clang.exe') }
if (-not $clang) { throw 'windows-setup: clang.exe not found (install LLVM 19+ or set BLOOD_CC)' }
$clangBin = Split-Path -Parent $clang
$verText = (Invoke-NativeCapture $clang @('--version')).Text
if ($verText -notmatch 'clang version (\d+)\.(\d+)') { throw "windows-setup: cannot read clang version: $verText" }
$clangMajor = [int]$Matches[1]
if ($clangMajor -lt 19) { throw "windows-setup: clang $clangMajor is too old (Blood needs 19+)" }

$lldLink = Find-First @((Join-Path $clangBin 'lld-link.exe'), 'lld-link.exe')
if (-not $lldLink) { throw "windows-setup: lld-link.exe not found next to $clang or on PATH" }
$llvmAr      = Find-First @((Join-Path $clangBin 'llvm-ar.exe'), 'llvm-ar.exe')
$llvmDlltool = Find-First @((Join-Path $clangBin 'llvm-dlltool.exe'), 'llvm-dlltool.exe')
$llvmReadobj = Find-First @((Join-Path $clangBin 'llvm-readobj.exe'), 'llvm-readobj.exe')

$rtLib = (Invoke-NativeQuiet $clang @('--target=x86_64-pc-windows-msvc', '--rtlib=compiler-rt', '--print-libgcc-file-name')).Text.Trim()
if ([string]::IsNullOrWhiteSpace($rtLib) -or -not (Test-Path -LiteralPath $rtLib)) {
    throw "windows-setup: compiler-rt builtins library not found for $clang (expected clang_rt.builtins-x86_64.lib)"
}
Ok "clang $clangMajor -> $clang (lld-link, compiler-rt ok)"

$msvcToolDir = $null
$msvcLabel = ''
if (-not [string]::IsNullOrWhiteSpace($MsvcDir)) {
    if (-not (Test-Path -LiteralPath $MsvcDir -PathType Container)) {
        throw "windows-setup: -MsvcDir directory not found: $MsvcDir"
    }
    $msvcCand = (Resolve-Path -LiteralPath $MsvcDir).Path
    if ($msvcCand.Length -gt 3) { $msvcCand = $msvcCand.TrimEnd('\') }
    if ((Test-Path -LiteralPath (Join-Path $msvcCand 'include') -PathType Container) -and
        (Test-Path -LiteralPath (Join-Path $msvcCand 'lib\x64') -PathType Container)) {
        $msvcToolDir = $msvcCand
        $msvcLabel = Split-Path -Leaf $msvcToolDir
    } elseif (Test-Path -LiteralPath (Join-Path $msvcCand 'VC\Tools\MSVC') -PathType Container) {
        $msvcVers = @(Get-ChildItem -LiteralPath (Join-Path $msvcCand 'VC\Tools\MSVC') -Directory -ErrorAction SilentlyContinue |
            Sort-Object { [version]($_.Name -replace '[^0-9.].*$', '') } -Descending)
        if ($msvcVers.Count -eq 0) { throw "windows-setup: no MSVC toolset under $msvcCand\VC\Tools\MSVC" }
        $msvcToolDir = $msvcVers[0].FullName
        $msvcLabel = $msvcVers[0].Name
    } else {
        throw "windows-setup: MSVC x64 headers/libs missing under $msvcCand (expected include and lib\x64, or VC\Tools\MSVC\<version>)"
    }
} else {
    $vswhere = Find-First @('C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe')
    $vsRoot = $null
    if ($vswhere) {
        $vsRes = Invoke-NativeQuiet $vswhere @('-latest', '-products', '*', '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property', 'installationPath')
        if ($vsRes.ExitCode -eq 0 -and $vsRes.Lines.Count -gt 0) {
            $vsRoot = ($vsRes.Lines | Where-Object { -not [string]::IsNullOrWhiteSpace($_) } | Select-Object -First 1)
        }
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
        ) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    }
    if (-not $vsRoot) { throw 'windows-setup: Visual Studio C++ Build Tools not found (pass -MsvcDir or set VCToolsInstallDir)' }
    $msvcVers = @(Get-ChildItem (Join-Path $vsRoot 'VC\Tools\MSVC') -Directory -ErrorAction SilentlyContinue |
        Sort-Object { [version]($_.Name -replace '[^0-9.].*$', '') } -Descending)
    if ($msvcVers.Count -eq 0) { throw "windows-setup: no MSVC toolset under $vsRoot\VC\Tools\MSVC" }
    $msvcToolDir = $msvcVers[0].FullName
    $msvcLabel = $msvcVers[0].Name
}
$msvcInc = Join-Path $msvcToolDir 'include'
$msvcLib = Join-Path $msvcToolDir 'lib\x64'
if (-not (Test-Path -LiteralPath $msvcInc -PathType Container) -or -not (Test-Path -LiteralPath $msvcLib -PathType Container)) {
    throw "windows-setup: MSVC x64 headers/libs missing under $msvcToolDir"
}
Ok "MSVC $msvcLabel -> $msvcToolDir"

$sdkRoot = 'C:\Program Files (x86)\Windows Kits\10'
if (-not [string]::IsNullOrWhiteSpace($WindowsSdkDir)) {
    if (-not (Test-Path -LiteralPath $WindowsSdkDir -PathType Container)) {
        throw "windows-setup: -WindowsSdkDir directory not found: $WindowsSdkDir"
    }
    $sdkRoot = (Resolve-Path -LiteralPath $WindowsSdkDir).Path
    if ($sdkRoot.Length -gt 3) { $sdkRoot = $sdkRoot.TrimEnd('\') }
}
$sdkLibBase = Join-Path $sdkRoot 'Lib'
$sdkIncBase = Join-Path $sdkRoot 'Include'
$sdkWantVer = if ([string]::IsNullOrWhiteSpace($WindowsSdkVersion)) { '' } else { $WindowsSdkVersion.Trim().TrimEnd('\', '/') }
if ($sdkWantVer) {
    $sdkv = $sdkWantVer
    $sdkRequired = @(
        (Join-Path $sdkIncBase "$sdkv\ucrt"),
        (Join-Path $sdkIncBase "$sdkv\um"),
        (Join-Path $sdkIncBase "$sdkv\shared"),
        (Join-Path $sdkLibBase "$sdkv\ucrt\x64"),
        (Join-Path $sdkLibBase "$sdkv\um\x64")
    )
    foreach ($req in $sdkRequired) {
        if (-not (Test-Path -LiteralPath $req -PathType Container)) {
            throw "windows-setup: Windows SDK $sdkv is missing required directory: $req"
        }
    }
} else {
    $sdkVer = $null
    if (Test-Path -LiteralPath $sdkIncBase -PathType Container) {
        $sdkVer = Get-ChildItem -LiteralPath $sdkIncBase -Directory -ErrorAction SilentlyContinue |
            Where-Object {
                ($_.Name -match '^\d+\.\d+(\.\d+){0,2}$') -and
                (Test-Path -LiteralPath (Join-Path $_.FullName 'ucrt') -PathType Container) -and
                (Test-Path -LiteralPath (Join-Path $_.FullName 'um') -PathType Container) -and
                (Test-Path -LiteralPath (Join-Path $_.FullName 'shared') -PathType Container) -and
                (Test-Path -LiteralPath (Join-Path $sdkLibBase "$($_.Name)\ucrt\x64") -PathType Container) -and
                (Test-Path -LiteralPath (Join-Path $sdkLibBase "$($_.Name)\um\x64") -PathType Container)
            } |
            Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
    }
    if (-not $sdkVer) { throw "windows-setup: Windows 10/11 SDK headers/libs not found under $sdkRoot (pass -WindowsSdkDir or set WindowsSdkDir)" }
    $sdkv = $sdkVer.Name
}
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
$wgpuUrl = "https://github.com/gfx-rs/wgpu-native/releases/download/$WgpuVersion/wgpu-windows-x86_64-msvc-release.zip"
Get-VerifiedArchive $wgpuUrl $wgpuZip $WgpuSha256 $wgpuZipName
$wgpuX = Join-Path $Dl "wgpu-$WgpuVersion"
if ($Force -or -not (Test-Path -LiteralPath (Join-Path $wgpuX 'include\webgpu\webgpu.h'))) {
    Expand-WithTar $wgpuZip $wgpuX
}
New-Item -ItemType Directory -Force -Path (Join-Path $Inc 'webgpu') | Out-Null
Copy-File (Join-Path $wgpuX 'include\webgpu\webgpu.h') (Join-Path $Inc 'webgpu\webgpu.h')
Copy-File (Join-Path $wgpuX 'include\webgpu\wgpu.h')   (Join-Path $Inc 'webgpu\wgpu.h')
Copy-File (Join-Path $wgpuX 'lib\wgpu_native.dll.lib')  (Join-Path $Lib 'wgpu_native.lib')
Copy-File (Join-Path $wgpuX 'lib\wgpu_native.dll')      (Join-Path $Bin 'wgpu_native.dll')
$hdr = [System.IO.File]::ReadAllText((Join-Path $Inc 'webgpu\webgpu.h'), $Utf8NoBom)
if ($hdr -notmatch 'wgpuCreateInstance') { throw 'windows-setup: webgpu.h does not look like a wgpu-native header' }
Ok "headers -> $Inc\webgpu, import lib -> $Lib\wgpu_native.lib, dll -> $Bin\wgpu_native.dll"

# --------------------------------------------------------------------- ffmpeg
Step 'Installing FFmpeg development libraries'
$ffFlavor = 'custom'
$ffStampFile = Join-Path $Share 'ffmpeg.stamp'
$ffWantStamp = ''
$ffRequiredLibs = @('avcodec.lib', 'avformat.lib', 'avutil.lib', 'swscale.lib')
$ffDllPrefixes = @('avcodec', 'avformat', 'avutil', 'avfilter', 'avdevice', 'swscale', 'swresample')

if ([string]::IsNullOrWhiteSpace($FfmpegRoot)) {
    $ffSpec = $FfmpegSpecs[$FfmpegLicense]
    $ffName = $ffSpec.Name
    $ffSha  = $ffSpec.Sha256
    $ffFlavor = $FfmpegLicense
    $ffZipName = "$ffName.zip"
    $ffZip = Join-Path $Dl $ffZipName
    $ffUrl = "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/$FfmpegTag/$ffZipName"
    Get-VerifiedArchive $ffUrl $ffZip $ffSha $ffZipName
    $ffExtract = Join-Path $Dl "ffmpeg-$FfmpegLicense"
    $FfmpegRoot = Join-Path $ffExtract $ffName
    $ffWantStamp = "shortlib-v1|$ffFlavor|$ffSha|$llvmDlltool"
    if ($Force -or -not (Test-Path -LiteralPath (Join-Path $FfmpegRoot 'include\libavcodec\avcodec.h'))) {
        Expand-WithTar $ffZip $ffExtract
        if (-not (Test-Path -LiteralPath (Join-Path $FfmpegRoot 'include\libavcodec\avcodec.h'))) {
            $sub = @(Get-ChildItem -LiteralPath $ffExtract -Directory | Select-Object -First 1)
            if ($sub.Count -gt 0 -and (Test-Path -LiteralPath (Join-Path $sub[0].FullName 'include\libavcodec\avcodec.h'))) {
                $FfmpegRoot = $sub[0].FullName
            } else {
                throw "windows-setup: extracted FFmpeg archive is missing include\libavcodec\avcodec.h"
            }
        }
    }
} elseif (-not (Test-Path -LiteralPath $FfmpegRoot -PathType Container)) {
    throw "windows-setup: -FfmpegRoot directory not found: $FfmpegRoot"
}

$ffReady = $false
if (-not $Force -and $ffWantStamp -and (Test-Path -LiteralPath $ffStampFile)) {
    $curStamp = ([System.IO.File]::ReadAllText($ffStampFile, $Utf8NoBom)).Trim()
    if ($curStamp -eq $ffWantStamp) {
        $ffReady = $true
        foreach ($n in $ffRequiredLibs) {
            if (-not (Test-Path -LiteralPath (Join-Path $Lib $n))) { $ffReady = $false; break }
        }
        foreach ($e in @('ffmpeg.exe', 'ffprobe.exe')) {
            if (-not (Test-Path -LiteralPath (Join-Path $Bin $e))) { $ffReady = $false; break }
        }
        if (-not (Test-Path -LiteralPath (Join-Path $Inc 'libavcodec\avcodec.h'))) { $ffReady = $false }
        if (@(Get-ChildItem (Join-Path $Bin 'avcodec-*.dll') -ErrorAction SilentlyContinue).Count -eq 0) { $ffReady = $false }
    }
}

if ($ffReady) {
    Ok "FFmpeg ($ffFlavor) up to date with short-format import libs -> $Win"
} else {
    $ffInc = Join-Path $FfmpegRoot 'include'
    $ffLib = Join-Path $FfmpegRoot 'lib'
    $ffBin = Join-Path $FfmpegRoot 'bin'
    foreach ($m in @('libavcodec', 'libavformat', 'libavutil', 'libswscale', 'libswresample', 'libavfilter', 'libavdevice')) {
        $s = Join-Path $ffInc $m
        if (Test-Path -LiteralPath $s) { Copy-Dir $s (Join-Path $Inc $m) }
    }
    $resolvedBin = (Resolve-Path -LiteralPath $Bin).Path
    $sameBin = $false
    if (Test-Path -LiteralPath $ffBin) {
        $sameBin = ((Resolve-Path -LiteralPath $ffBin).Path -ieq $resolvedBin)
    }
    if (-not $sameBin) {
        foreach ($pfx in $ffDllPrefixes) {
            Get-ChildItem (Join-Path $Bin "$pfx-*.dll") -ErrorAction SilentlyContinue | Remove-Item -Force
        }
    }
    Get-ChildItem (Join-Path $ffLib '*.lib') -ErrorAction SilentlyContinue | ForEach-Object {
        Copy-File $_.FullName (Join-Path $Lib $_.Name)
    }
    Get-ChildItem (Join-Path $ffLib '*.dll') -ErrorAction SilentlyContinue | ForEach-Object {
        Copy-File $_.FullName (Join-Path $Bin $_.Name)
    }
    Get-ChildItem (Join-Path $ffBin '*.dll') -ErrorAction SilentlyContinue | ForEach-Object {
        Copy-File $_.FullName (Join-Path $Bin $_.Name)
    }

    # FFmpeg-Builds ships GNU dlltool long-format .lib archives that lld-link
    # silently refuses to /DELAYLOAD, and .def files without a LIBRARY header.
    # Regenerate short-format COFF import libraries with llvm-dlltool -D <dll>.
    $ffDefs = @(Get-ChildItem (Join-Path $ffLib '*.def') -ErrorAction SilentlyContinue | Sort-Object Name)
    $regenCount = 0
    if ($ffDefs.Count -gt 0) {
        if (-not $llvmDlltool) {
            throw "windows-setup: llvm-dlltool.exe not found next to $clang or on PATH; required to regenerate short-format FFmpeg import libraries for /DELAYLOAD"
        }
        foreach ($def in $ffDefs) {
            $stem = $def.BaseName
            $base = $stem -replace '-\d+$', ''
            $dllName = "$stem.dll"
            if (-not (Test-Path -LiteralPath (Join-Path $Bin $dllName))) {
                $matchesDll = @(Get-ChildItem (Join-Path $Bin "$base-*.dll") -ErrorAction SilentlyContinue)
                if ($matchesDll.Count -eq 1) { $dllName = $matchesDll[0].Name }
            }
            $outLib = Join-Path $Lib "$base.lib"
            $tmpLib = Join-Path $Lib "$base.lib.tmp.$PID"
            if (Test-Path -LiteralPath $tmpLib) { Remove-Item -LiteralPath $tmpLib -Force }
            & $llvmDlltool -m i386:x86-64 -D $dllName -d $def.FullName -l $tmpLib
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $tmpLib)) {
                Remove-Item -LiteralPath $tmpLib -Force -ErrorAction SilentlyContinue
                throw "windows-setup: llvm-dlltool failed for $($def.Name) (exit $LASTEXITCODE)"
            }
            Move-Item -LiteralPath $tmpLib -Destination $outLib -Force
            $regenCount++
        }
    }

    foreach ($e in @('ffmpeg.exe', 'ffprobe.exe')) {
        $exe = Find-First @((Join-Path $ffBin $e), (Join-Path $ffLib $e), $e)
        if (-not $exe) { throw "windows-setup: $e missing from FFmpeg prefix and PATH" }
        Copy-File $exe (Join-Path $Bin $e)
    }
    foreach ($n in $ffRequiredLibs) {
        if (-not (Test-Path -LiteralPath (Join-Path $Lib $n))) {
            throw "windows-setup: FFmpeg import library $n missing under $ffLib"
        }
    }
    $ffLicSrc = Find-First @((Join-Path $FfmpegRoot 'LICENSE.txt'), (Join-Path $FfmpegRoot 'LICENSE'))
    $ffLicDst = Join-Path $Share 'FFmpeg-LICENSE.txt'
    if ($ffLicSrc) {
        Copy-File $ffLicSrc $ffLicDst
    } elseif (Test-Path -LiteralPath $ffLicDst) {
        Remove-Item -LiteralPath $ffLicDst -Force
    }
    Write-Utf8Lf (Join-Path $Share 'ffmpeg-flavor.txt') $ffFlavor
    if ($ffWantStamp) {
        Write-Utf8Lf $ffStampFile $ffWantStamp
    } elseif (Test-Path -LiteralPath $ffStampFile) {
        Remove-Item -LiteralPath $ffStampFile -Force
    }
    if ($regenCount -gt 0) {
        Ok "FFmpeg ($ffFlavor) -> include/libav*, $regenCount short-format lib/*.lib (llvm-dlltool), bin/*.dll"
    } else {
        Ok "FFmpeg ($ffFlavor) $FfmpegRoot -> include/libav*, lib/av*.lib, bin/*.dll"
    }
}

# ----------------------------------------------------------------------- zlib
Step 'Installing zlib'
$zlibStampFile = Join-Path $Share 'zlib.stamp'
if (-not [string]::IsNullOrWhiteSpace($ZlibRoot)) {
    if (-not (Test-Path -LiteralPath $ZlibRoot -PathType Container)) {
        throw "windows-setup: -ZlibRoot directory not found: $ZlibRoot"
    }
    Copy-File (Join-Path $ZlibRoot 'include\zlib.h')  (Join-Path $Inc 'zlib.h')
    Copy-File (Join-Path $ZlibRoot 'include\zconf.h') (Join-Path $Inc 'zconf.h')
    $zlibLib = Find-First @(
        (Join-Path $ZlibRoot 'lib\libz_st.lib'),
        (Join-Path $ZlibRoot 'lib\zlib.lib'),
        (Join-Path $ZlibRoot 'lib\zlibstatic.lib')
    )
    if (-not $zlibLib) {
        throw "windows-setup: no zlib library (libz_st.lib, zlib.lib, or zlibstatic.lib) found under $(Join-Path $ZlibRoot 'lib')"
    }
    Copy-File $zlibLib (Join-Path $Lib 'zlib.lib')
    foreach ($zlibDllName in @('zlib.dll', 'zlib1.dll')) {
        $zlibDllPath = Join-Path $ZlibRoot "bin\$zlibDllName"
        if (Test-Path -LiteralPath $zlibDllPath) { Copy-File $zlibDllPath (Join-Path $Bin $zlibDllName) }
    }
    if (Test-Path -LiteralPath $zlibStampFile) { Remove-Item -LiteralPath $zlibStampFile -Force }
    Ok "zlib from $ZlibRoot -> $Lib\zlib.lib"
} else {
    $zlibTarName = "zlib-$ZlibVersion.tar.gz"
    $zlibTar = Join-Path $Dl $zlibTarName
    $zlibUrl = "https://github.com/madler/zlib/releases/download/v$ZlibVersion/$zlibTarName"
    Get-VerifiedArchive $zlibUrl $zlibTar $ZlibSha256 $zlibTarName
    $zlibWantStamp = "$ZlibSha256|$clang|md-v1"
    $zlibReady = (-not $Force) -and
        (Test-Path -LiteralPath (Join-Path $Lib 'zlib.lib')) -and
        (Test-Path -LiteralPath (Join-Path $Inc 'zlib.h')) -and
        (Test-Path -LiteralPath (Join-Path $Inc 'zconf.h')) -and
        (Test-Path -LiteralPath $zlibStampFile) -and
        (([System.IO.File]::ReadAllText($zlibStampFile, $Utf8NoBom)).Trim() -eq $zlibWantStamp)
    if ($zlibReady) {
        Ok "zlib $ZlibVersion static (/MD) up to date -> $Lib\zlib.lib"
    } else {
        if (-not $llvmAr) {
            throw "windows-setup: llvm-ar.exe not found next to $clang or on PATH; required to build static zlib.lib"
        }
        $zlibX = Join-Path $Dl "zlib-$ZlibVersion-src"
        $zlibSrcDir = Join-Path $zlibX "zlib-$ZlibVersion"
        if ($Force -or -not (Test-Path -LiteralPath (Join-Path $zlibSrcDir 'zlib.h'))) {
            Expand-WithTar $zlibTar $zlibX
        }
        $zlibObjDir = Join-Path $Src "zlib-$ZlibVersion-obj"
        if (Test-Path -LiteralPath $zlibObjDir) { Remove-Item -LiteralPath $zlibObjDir -Recurse -Force }
        New-Item -ItemType Directory -Force -Path $zlibObjDir | Out-Null

        $hadInc = Test-Path -LiteralPath 'Env:INCLUDE'
        $oldInc = $env:INCLUDE
        $objs = @()
        try {
            $env:INCLUDE = $IncludeList
            foreach ($cName in $ZlibSources) {
                $cFile = Join-Path $zlibSrcDir $cName
                $oFile = Join-Path $zlibObjDir ($cName -replace '\.c$', '.obj')
                & $clang --target=x86_64-pc-windows-msvc -O2 -fms-runtime-lib=dll -D_CRT_SECURE_NO_WARNINGS `
                    -I $zlibSrcDir -c $cFile -o $oFile
                if ($LASTEXITCODE -ne 0) {
                    throw "windows-setup: failed to compile zlib source $cName (exit $LASTEXITCODE)"
                }
                $objs += $oFile
            }
        } finally {
            Set-OrRemoveEnv 'INCLUDE' $oldInc $hadInc
        }
        $zlibOut = Join-Path $Lib 'zlib.lib'
        $zlibTmp = Join-Path $Lib "zlib.lib.tmp.$PID"
        if (Test-Path -LiteralPath $zlibTmp) { Remove-Item -LiteralPath $zlibTmp -Force }
        & $llvmAr rcs $zlibTmp @objs
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $zlibTmp)) {
            Remove-Item -LiteralPath $zlibTmp -Force -ErrorAction SilentlyContinue
            throw "windows-setup: llvm-ar failed to create zlib.lib (exit $LASTEXITCODE)"
        }
        Move-Item -LiteralPath $zlibTmp -Destination $zlibOut -Force
        Copy-File (Join-Path $zlibSrcDir 'zlib.h')  (Join-Path $Inc 'zlib.h')
        Copy-File (Join-Path $zlibSrcDir 'zconf.h') (Join-Path $Inc 'zconf.h')
        foreach ($staleDll in @('zlib.dll', 'zlib1.dll')) {
            $sp = Join-Path $Bin $staleDll
            if (Test-Path -LiteralPath $sp) { Remove-Item -LiteralPath $sp -Force }
        }
        Write-Utf8Lf $zlibStampFile $zlibWantStamp
        Ok "zlib $ZlibVersion built statically ($($ZlibSources.Count) objects, /MD) -> $zlibOut"
    }
}

# --------------------------------------------------------------------- blood
Step "Installing the Blood $BloodVersion compiler"

# PS 5.1 cannot enumerate the deep k2-std proofs with LongPathsEnabled=0.
# Only purge disposable siblings allocated by Install-BloodTree. Robocopy
# supports long paths; exclude junctions and never recurse with Remove-Item.
function Remove-BloodScratch([string]$path) {
    $empty = Join-Path $Win ([IO.Path]::GetRandomFileName())
    try {
        if (Test-ReparsePoint $path) { throw "refusing to purge reparse point $path" }
        New-Item -ItemType Directory -Path $empty | Out-Null
        try {
            & robocopy.exe $empty $path /E /PURGE /XJ /SL /R:0 /W:0 /NFL /NDL /NJH /NJS /NP | Out-Null
            if ($LASTEXITCODE -ge 8) { throw "robocopy exit $LASTEXITCODE" }
            [IO.Directory]::Delete($path)
        } finally {
            [IO.Directory]::Delete($empty)
        }
    } catch {
        Warn "Could not clean Blood staging directory ${path}: $_"
    }
}

function Install-BloodTree([string]$dest, [scriptblock]$prepare, [scriptblock]$commit = {}) {
    $parent = Split-Path -Parent $dest
    $stage = Join-Path $parent ([IO.Path]::GetRandomFileName())
    $backup = Join-Path $parent ([IO.Path]::GetRandomFileName())
    if (Test-ReparsePoint $dest) { throw "windows-setup: refusing to replace junction or symlink $dest" }
    New-Item -ItemType Directory -Path $stage | Out-Null
    try {
        & $prepare $stage
        $existing = Test-Path -LiteralPath $dest
        if ($existing) { [IO.Directory]::Move($dest, $backup) }
        try {
            [IO.Directory]::Move($stage, $dest)
            try { & $commit } catch {
                [IO.Directory]::Move($dest, $stage)
                throw
            }
        } catch {
            if ($existing) { [IO.Directory]::Move($backup, $dest) }
            throw
        }
        if ($existing) { Remove-BloodScratch $backup }
    } finally {
        if (Test-Path -LiteralPath $stage) { Remove-BloodScratch $stage }
    }
}

function Find-BloodRoot([string]$dir) {
    if (-not (Test-Path -LiteralPath (Join-Path $dir 'bin\blood.exe') -PathType Leaf)) {
        $sub = @(Get-ChildItem -LiteralPath $dir -Directory)
        if ($sub.Count -ne 1) { return }
        $dir = $sub[0].FullName
    }
    if ((Test-Path -LiteralPath (Join-Path $dir 'bin\blood.exe') -PathType Leaf) -and
        (Test-Path -LiteralPath (Join-Path $dir 'share\blood\std-store\sysroot.k2') -PathType Leaf)) {
        return $dir
    }
}

$bloodExtracted = $null
function Ensure-BloodArchive {
    if ($script:bloodExtracted) { return $script:bloodExtracted }
    $bloodZip = Join-Path $Dl $BloodZipName
    $bloodUrl = "https://github.com/$BloodRepo/releases/download/v$BloodVersion/$BloodZipName"
    Get-VerifiedArchive $bloodUrl $bloodZip $BloodZipSha256 $BloodZipName "v$BloodVersion" $BloodZipName
    $bloodX = Join-Path $Dl "blood-$BloodVersion-windows-x86_64"
    if (Test-ReparsePoint $bloodX) { throw "windows-setup: refusing to use linked Blood cache $bloodX" }
    # An interrupted legacy deletion can leave both shallow files present.
    $stamp = Join-Path $bloodX '.complete'
    if ($Force -or -not (Test-Path -LiteralPath $stamp -PathType Leaf) -or
        ([IO.File]::ReadAllText($stamp).Trim() -ne $BloodZipSha256) -or -not (Find-BloodRoot $bloodX)) {
        Install-BloodTree $bloodX {
            param($dir)
            Invoke-TarExtract $bloodZip $dir
            if (-not (Find-BloodRoot $dir)) {
                throw "windows-setup: $BloodZipName is missing bin\blood.exe or share\blood\std-store\sysroot.k2"
            }
            Write-Utf8Lf (Join-Path $dir '.complete') $BloodZipSha256
        }
    }
    $script:bloodExtracted = Find-BloodRoot $bloodX
    return $script:bloodExtracted
}

$tcBlood = Join-Path $TcDir 'bin\blood.exe'
$tcShaFile = Join-Path $TcDir '.sha256'
$tcValid = (Test-Path -LiteralPath $tcBlood) -and
    (Test-Path -LiteralPath $tcShaFile) -and
    (([System.IO.File]::ReadAllText($tcShaFile, $Utf8NoBom)).Trim().ToLowerInvariant() -eq $BloodZipSha256)

# Ignore BLOOD_BIN pointing at our own staged target\win\bin\blood.exe (for example after
# sourcing env.ps1/env.sh) so -Force and version bumps are not blocked by a self-copy.
$stagedBloodFull = [System.IO.Path]::GetFullPath((Join-Path $Bin 'blood.exe'))
if (-not [string]::IsNullOrWhiteSpace($BloodSource)) {
    $candBlood = Find-First @($BloodSource)
    $candFull = ''
    if ($candBlood) {
        $candFull = [System.IO.Path]::GetFullPath($candBlood)
    } elseif ($BloodSource -match '[/\\]' -or $BloodSource -match '^[A-Za-z]:') {
        $candFull = [System.IO.Path]::GetFullPath($BloodSource)
    }
    if ($candFull -and ($candFull -ieq $stagedBloodFull)) {
        $BloodSource = ''
    }
}
$customBlood = -not [string]::IsNullOrWhiteSpace($BloodSource)
if ($customBlood) {
    $bloodSrc = Find-First @($BloodSource)
    if (-not $bloodSrc) { throw "windows-setup: -BloodSource not found: $BloodSource" }
} elseif ($tcValid) {
    $bloodSrc = $tcBlood
} else {
    $bx = Ensure-BloodArchive
    $bloodSrc = Join-Path $bx 'bin\blood.exe'
}

# Publish the compiler last so a failed store copy or version probe leaves
# the working compiler/store pair intact.
function Install-BloodCompiler {
    $candidate = Join-Path $Bin (([IO.Path]::GetRandomFileName()) + '.exe')
    [IO.File]::Copy($bloodSrc, $candidate)
    try {
        $result = Invoke-NativeCapture $candidate @('--version')
        $version = $result.Text.Trim()
        if ($result.ExitCode -ne 0) { throw "windows-setup: blood.exe --version failed: $version" }
        if (Test-Path -LiteralPath $stagedBloodFull) {
            [IO.File]::Replace($candidate, $stagedBloodFull, [System.Management.Automation.Language.NullString]::Value)
        } else {
            [IO.File]::Move($candidate, $stagedBloodFull)
        }
        Ok "$version -> $stagedBloodFull"
    } finally {
        if (Test-Path -LiteralPath $candidate) { Remove-Item -LiteralPath $candidate -Force }
    }
}

# ------------------------------------------------------------ sealed std store
Step 'Installing the sealed Blood std store'
$stagedStoreFull = [System.IO.Path]::GetFullPath($Store).TrimEnd('\')
if (-not $customBlood -and -not [string]::IsNullOrWhiteSpace($StdStore)) {
    if ($StdStore -match '[/\\]' -or $StdStore -match '^[A-Za-z]:') {
        $candStoreFull = [System.IO.Path]::GetFullPath($StdStore).TrimEnd('\')
        if ($candStoreFull -ieq $stagedStoreFull) { $StdStore = '' }
    }
}
$stdSrc = $null
if (-not [string]::IsNullOrWhiteSpace($StdStore)) {
    if (-not (Test-Path -LiteralPath (Join-Path $StdStore 'sysroot.k2'))) {
        throw "windows-setup: -StdStore is missing sysroot.k2: $StdStore"
    }
    $stdSrc = (Resolve-Path -LiteralPath $StdStore).Path
} else {
    $bloodSrcDir = Split-Path -Parent $bloodSrc
    $bloodSrcParent = Split-Path -Parent $bloodSrcDir
    $stdCandidates = @(
        (Join-Path $bloodSrcDir 'std-store'),
        (Join-Path $bloodSrcParent 'share\blood\std-store'),
        (Join-Path $bloodSrcParent 'share\blood\std-store.current'),
        (Join-Path $TcDir 'share\blood\std-store'),
        (Join-Path $TcDir 'bin\std-store')
    )
    foreach ($sc in $stdCandidates) {
        if (Test-Path -LiteralPath (Join-Path $sc 'sysroot.k2')) {
            $stdSrc = (Resolve-Path -LiteralPath $sc).Path
            break
        }
    }
    if (-not $stdSrc -and -not $customBlood) {
        $bx = Ensure-BloodArchive
        $stdSrc = (Resolve-Path -LiteralPath (Join-Path $bx 'share\blood\std-store')).Path
    }
}

$dstSysroot = Join-Path $Store 'sysroot.k2'
$needCopy = $false
if ($stdSrc) {
    $sameStore = (Test-Path -LiteralPath $Store) -and ((Resolve-Path -LiteralPath $Store).Path -ieq $stdSrc)
    if ($sameStore) {
        Ok "std-store already staged -> $Store"
    } else {
        $needCopy = $Force -or -not (Test-Path -LiteralPath $dstSysroot)
        $reason = 'installed'
        if (-not $needCopy) {
            $srcHash = Get-Sha256Hex (Join-Path $stdSrc 'sysroot.k2')
            $dstHash = Get-Sha256Hex $dstSysroot
            if ($srcHash -ne $dstHash) {
                $needCopy = $true
                $reason = 'refreshed (sysroot.k2 changed)'
            } else {
                # Legacy Remove-Item could leave sysroot.k2 but remove proofs.
                # List only: bit 0 means robocopy would copy one or more files.
                & robocopy.exe $stdSrc $Store /L /E /XJ /XX /R:0 /W:0 /NFL /NDL /NJH /NJS /NP | Out-Null
                if ($LASTEXITCODE -ge 8) { throw "windows-setup: cannot compare std-store (exit $LASTEXITCODE)" }
                $needCopy = ($LASTEXITCODE -band 1) -ne 0
            }
        }
        if ($needCopy) {
            Install-BloodTree $Store {
                param($dir)
                Copy-Dir $stdSrc $dir @('/R:0', '/W:0')
                if (-not (Test-Path -LiteralPath (Join-Path $dir 'sysroot.k2') -PathType Leaf)) {
                    throw "windows-setup: copied std-store is missing sysroot.k2"
                }
            } { Install-BloodCompiler }
            Ok "std-store $reason -> $Store"
        } else {
            Ok "std-store up to date -> $Store"
        }
    }
} elseif (Test-Path -LiteralPath $dstSysroot) {
    Ok "keeping existing std-store -> $Store"
} else {
    throw 'windows-setup: no sealed std-store found for -BloodSource; pass -StdStore'
}
if (-not (Test-Path -LiteralPath $dstSysroot)) { throw "windows-setup: invalid std-store: $Store" }
if (-not $needCopy) { Install-BloodCompiler }

# --------------------------------------------------------- workspace packages
if ($NoPkg) {
    Step 'Skipping workspace packages (-NoPkg)'
} else {
    Step "Checking workspace packages ($($PkgTopDirs.Count) dirs, $($PkgMembers.Count) members)"
    $pkgRoot = Join-Path $Root 'pkg'
    if (Test-ReparsePoint $pkgRoot) {
        throw 'windows-setup: existing pkg/ is a symlink or junction; move it aside and rerun (pkg/ must be a real copy)'
    }
    $pkgExists = Test-Path -LiteralPath $pkgRoot
    if ($pkgExists -and -not $Force) {
        if (-not (Test-ValidPkgDir $pkgRoot)) {
            throw 'windows-setup: existing pkg/ is incomplete or contains a symlink/junction. Move it aside, rerun with -Force, or pass -NoPkg.'
        }
        Ok "pkg/ valid ($($PkgTopDirs.Count) dirs, $($PkgMembers.Count) package.blood members, no junctions)"
    } else {
        $pkgSrc = $null
        if (-not [string]::IsNullOrWhiteSpace($Packages)) {
            if (Test-Path -LiteralPath (Join-Path $Packages 'abi') -PathType Container) {
                $pkgSrc = $Packages
            } elseif (Test-Path -LiteralPath (Join-Path $Packages 'pkg\abi') -PathType Container) {
                $pkgSrc = Join-Path $Packages 'pkg'
            } else {
                throw "windows-setup: -Packages does not contain pkg/ directories: $Packages"
            }
        } elseif (Test-ValidPkgDir (Join-Path $TcDir 'pkg')) {
            $pkgSrc = Join-Path $TcDir 'pkg'
        } else {
            $srcTarName = "blood-$BloodSha.tar.gz"
            $srcTar = Join-Path $Dl $srcTarName
            $srcUrl = "https://github.com/$BloodRepo/archive/$BloodSha.tar.gz"
            Get-VerifiedArchive $srcUrl $srcTar $BloodSrcSha256 $srcTarName '' '' 'update $BloodSrcSha256 in scripts/windows-setup.ps1 alongside scripts/BLOOD_SHA'
            $srcX = Join-Path $Dl "blood-src-$BloodSha9"
            $prefix = "blood-$BloodSha"
            $extractMembers = @()
            foreach ($d in $PkgTopDirs) { $extractMembers += "$prefix/pkg/$d" }
            if ($Force -or -not (Test-Path -LiteralPath (Join-Path $srcX "$prefix\pkg\abi\package.blood"))) {
                Expand-WithTar $srcTar $srcX $extractMembers
            }
            $pkgSrc = Join-Path $srcX "$prefix\pkg"
        }

        $pkgStage = Join-Path $Win ".pkg-stage.$PID"
        try {
            Stage-PkgSnapshot $pkgSrc $pkgStage
            if (Test-Path -LiteralPath $pkgRoot) {
                if (Test-ReparsePoint $pkgRoot) {
                    throw 'windows-setup: refusing to delete pkg/ junction'
                }
                Remove-Item -LiteralPath $pkgRoot -Recurse -Force
            }
            Move-Item -LiteralPath $pkgStage -Destination $pkgRoot -Force
        } finally {
            if (Test-Path -LiteralPath $pkgStage) {
                Remove-Item -LiteralPath $pkgStage -Recurse -Force -ErrorAction SilentlyContinue
            }
        }
        Ok "pkg/ staged ($($PkgTopDirs.Count) dirs, $($PkgMembers.Count) package.blood members, real copy)"
    }
}

# --------------------------------------------------------------- optional glslc
$glslcCandidates = @('glslc.exe', (Join-Path $Bin 'glslc.exe'))
if ($env:VULKAN_SDK) { $glslcCandidates += (Join-Path $env:VULKAN_SDK 'Bin\glslc.exe') }
$vkGlslc = @(Get-ChildItem 'C:\VulkanSDK\*\Bin\glslc.exe' -ErrorAction SilentlyContinue | Sort-Object FullName -Descending)
foreach ($g in $vkGlslc) { $glslcCandidates += $g.FullName }
$glslc = Find-First $glslcCandidates
$glslcExtraBin = ''
if ($glslc) {
    $glslcDir = Split-Path -Parent $glslc
    if (-not (Get-Command 'glslc.exe' -CommandType Application -ErrorAction SilentlyContinue) -and ($glslcDir -ine $Bin)) {
        $glslcExtraBin = $glslcDir
    }
    Ok "glslc -> $glslc"
} else {
    Warn 'Custom stamps require glslc.exe on PATH (Vulkan SDK or shaderc).'
}

# ---------------------------------------------------------------- env writers
Step 'Writing target/win/env.ps1 and target/win/env.sh'
$cxx = $clang -replace 'clang\.exe$', 'clang++.exe'
$psGlslcLine = ''
if ($glslcExtraBin) {
    $qGlslcPs = Quote-Ps $glslcExtraBin
    $psGlslcLine = "`nif ((`";`$env:PATH;`").IndexOf(`";`" + $qGlslcPs + `";`", [System.StringComparison]::OrdinalIgnoreCase) -lt 0) { `$env:PATH = $qGlslcPs + ';' + `$env:PATH }"
}
$qWinPs      = Quote-Ps ($Win.TrimEnd('\'))
$qClangBinPs = Quote-Ps $clangBin
$qClangPs    = Quote-Ps $clang
$qCxxPs      = Quote-Ps $cxx
$qIncPs      = Quote-Ps $IncludeList
$qLibPs      = Quote-Ps $LibList

$ps1 = @"
# Generated by scripts/windows-setup.ps1. Re-run that script to refresh; do not edit.
# Usage: . .\target\win\env.ps1
`$BloodWin  = $qWinPs
`$BloodRoot = Split-Path -Parent (Split-Path -Parent `$PSScriptRoot)$psGlslcLine
if ((`";`$env:PATH;`").IndexOf(`";`" + $qClangBinPs + `";`", [System.StringComparison]::OrdinalIgnoreCase) -lt 0) { `$env:PATH = $qClangBinPs + ';' + `$env:PATH }
if ((`";`$env:PATH;`").IndexOf(`";`$BloodWin\bin;`", [System.StringComparison]::OrdinalIgnoreCase) -lt 0) { `$env:PATH = "`$BloodWin\bin;" + `$env:PATH }
if (-not `$env:BLOOD_BIN)       { `$env:BLOOD_BIN       = "`$BloodWin\bin\blood.exe" }
if (-not `$env:BLOOD_STD_STORE) { `$env:BLOOD_STD_STORE = "`$BloodWin\std-store" }
if (-not `$env:BLOOD_CC)        { `$env:BLOOD_CC        = $qClangPs }
`$env:CC                    = $qClangPs
`$env:CXX                   = $qCxxPs
`$env:INCLUDE               = $qIncPs
`$env:LIB                   = $qLibPs
`$env:CPATH                 = "`$BloodWin\include"
`$env:LIBRARY_PATH          = "`$BloodWin\lib"
`$env:WGPU_HOME             = `$BloodWin
`$env:BLOODSHOT_NATIVE_ROOT = `$BloodRoot
"@
Write-Utf8Lf (Join-Path $Win 'env.ps1') $ps1

$posixClang = ConvertTo-PosixPath $clang
$posixCxx = $posixClang -replace 'clang\.exe$', 'clang++.exe'
$posixClangDir = $posixClang -replace '/[^/]+$', ''
if (-not $posixClangDir) { $posixClangDir = ConvertTo-PosixPath $clangBin }

$shGlslcLine = ''
if ($glslcExtraBin) {
    $posixGlslcDir = ConvertTo-PosixPath $glslcExtraBin
    $qGlslcSh = Quote-Sh $posixGlslcDir
    $shGlslcLine = "`n_blood_glslc_bin=$qGlslcSh`ncase `":`$PATH:`" in *`":`${_blood_glslc_bin}:`"*) ;; *) export PATH=`"`${_blood_glslc_bin}:`$PATH`" ;; esac`nunset _blood_glslc_bin"
}

$qClangDirSh   = Quote-Sh $posixClangDir
$qClangSh      = Quote-Sh $posixClang
$qCxxSh        = Quote-Sh $posixCxx
$qBloodCcSh    = Quote-Sh $clang
$qIncSh        = Quote-Sh $IncludeList
$qLibSh        = Quote-Sh $LibList

$sh = @"
# Generated by scripts/windows-setup.ps1. Re-run that script to refresh; do not edit.
# Usage (Git Bash):  source target/win/env.sh
_blood_root="`$(cd "`$(dirname "`${BASH_SOURCE[0]}")/../.." && pwd)"
_blood_win="`$_blood_root/target/win"
_blood_win_w="`$(cygpath -w "`$_blood_win" 2>/dev/null || printf '%s' "`$_blood_win")"
_blood_clang_bin=$qClangDirSh$shGlslcLine
case ":`$PATH:" in *":`${_blood_clang_bin}:"*) ;; *) export PATH="`${_blood_clang_bin}:`$PATH" ;; esac
case ":`$PATH:" in *":`${_blood_win}/bin:"*) ;; *) export PATH="`${_blood_win}/bin:`$PATH" ;; esac
if [ -z "`${BLOOD_BIN:-}" ]; then export BLOOD_BIN="`$_blood_win/bin/blood.exe"; fi
if [ -z "`${BLOOD_STD_STORE:-}" ]; then export BLOOD_STD_STORE="`$_blood_win_w\\std-store"; fi
if [ -z "`${BLOOD_CC:-}" ]; then export BLOOD_CC=$qBloodCcSh; fi
export CC=$qClangSh
export CXX=$qCxxSh
export INCLUDE=$qIncSh
export LIB=$qLibSh
export CPATH="`$_blood_win_w\\include"
export LIBRARY_PATH="`$_blood_win_w\\lib"
export WGPU_HOME="`$_blood_win_w"
export BLOODSHOT_NATIVE_ROOT="`$(cygpath -w "`$_blood_root" 2>/dev/null || printf '%s' "`$_blood_root")"
unset _blood_clang_bin
"@
Write-Utf8Lf (Join-Path $Win 'env.sh') $sh
Ok 'env.ps1, env.sh written'

# ------------------------------------------------------------------- verify
if (-not $SkipVerify) {
    Step 'Verifying the toolchain and /DELAYLOAD imports'
    $probe = Join-Path $Src 'deps_check.c'
    $probeSrc = @'
/* Generated by scripts/windows-setup.ps1: every target/win dependency must compile, delay-load, and run. */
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
    Write-Utf8Lf $probe $probeSrc
    $probeExe = Join-Path $Src 'deps_check.exe'

    $delayDlls = New-Object System.Collections.Generic.List[string]
    if (Test-Path -LiteralPath (Join-Path $Bin 'wgpu_native.dll')) { $delayDlls.Add('wgpu_native.dll') }
    foreach ($pfx in @('avcodec', 'avformat', 'avutil', 'swscale')) {
        foreach ($f in @(Get-ChildItem (Join-Path $Bin "$pfx-*.dll") -ErrorAction SilentlyContinue | Sort-Object Name)) {
            $delayDlls.Add($f.Name)
        }
    }
    foreach ($zDll in @('zlib1.dll', 'zlib.dll')) {
        if (Test-Path -LiteralPath (Join-Path $Bin $zDll)) { $delayDlls.Add($zDll) }
    }
    $delayFlags = @()
    foreach ($d in $delayDlls) { $delayFlags += "-Wl,/DELAYLOAD:$d" }
    $delayFlags += '-Wl,/DEFAULTLIB:delayimp.lib'

    $hadInc  = Test-Path -LiteralPath 'Env:INCLUDE'
    $oldInc  = $env:INCLUDE
    $hadLib  = Test-Path -LiteralPath 'Env:LIB'
    $oldLib  = $env:LIB
    $hadPath = Test-Path -LiteralPath 'Env:PATH'
    $oldPath = $env:PATH
    $hadLink  = Test-Path -LiteralPath 'Env:LINK'
    $oldLink  = $env:LINK
    $hadULink = Test-Path -LiteralPath 'Env:_LINK_'
    $oldULink = $env:_LINK_
    try {
        $env:INCLUDE = $IncludeList
        $env:LIB = $LibList
        $env:PATH = "$Bin;$clangBin;$oldPath"
        if ($hadLink)  { Remove-Item -LiteralPath 'Env:LINK'   -ErrorAction SilentlyContinue }
        if ($hadULink) { Remove-Item -LiteralPath 'Env:_LINK_' -ErrorAction SilentlyContinue }

        & $clang --target=x86_64-pc-windows-msvc -std=c23 -O1 -fuse-ld=lld -fms-runtime-lib=dll `
            -I $Inc $probe -L $Lib -lwgpu_native -lzlib -lavcodec -lavformat -lavutil -lswscale `
            @delayFlags -o $probeExe
        if ($LASTEXITCODE -ne 0) { throw 'windows-setup: dependency probe failed to compile/link' }

        if ($llvmReadobj) {
            $impRes = Invoke-NativeCapture $llvmReadobj @('--coff-imports', $probeExe)
            if ($impRes.ExitCode -ne 0) { throw "windows-setup: llvm-readobj --coff-imports failed on deps_check.exe: $($impRes.Text)" }
            $impLines = $impRes.Lines
            $eager = New-Object System.Collections.Generic.List[string]
            $delayed = New-Object System.Collections.Generic.List[string]
            $section = ''
            $gotName = $false
            foreach ($rawLine in $impLines) {
                $line = [string]$rawLine
                if ($line -match '^Import \{$') { $section = 'eager'; $gotName = $false; continue }
                if ($line -match '^DelayImport \{$') { $section = 'delay'; $gotName = $false; continue }
                if ($line -match '^\}$') { $section = ''; $gotName = $false; continue }
                if ($section -and -not $gotName -and $line -match '^\s+Name:\s*(.+)$') {
                    $nm = $Matches[1].Trim().ToLowerInvariant()
                    $gotName = $true
                    if ($section -eq 'eager') { $eager.Add($nm) } else { $delayed.Add($nm) }
                }
            }
            $badEager = @()
            $missingDelay = @()
            foreach ($d in $delayDlls) {
                $dLower = $d.ToLowerInvariant()
                if ($eager.Contains($dLower)) { $badEager += $d }
                elseif (-not $delayed.Contains($dLower) -and $dLower -notlike 'zlib*') { $missingDelay += $d }
            }
            if ($badEager.Count -gt 0) {
                throw "windows-setup: deps_check.exe eagerly imported DLLs that must be delay-loaded: $($badEager -join ', ')"
            }
            if ($missingDelay.Count -gt 0) {
                throw "windows-setup: deps_check.exe missing expected DelayImport entries: $($missingDelay -join ', ')"
            }
            Ok "DelayImport verified: $($delayed -join ', ')"
        } else {
            Warn 'llvm-readobj.exe not found; skipped DelayImport table inspection'
        }

        $probeRes = Invoke-NativeCapture $probeExe
        if ($probeRes.ExitCode -ne 0) { throw "windows-setup: dependency probe failed to run: $($probeRes.Text)" }
        Ok ($probeRes.Text.Trim() -replace "`r?`n", ' | ')

        $bvRes = Invoke-NativeCapture (Join-Path $Bin 'blood.exe') @('--version')
        $bv = $bvRes.Text.Trim()
        if ($bvRes.ExitCode -ne 0) { throw "windows-setup: blood.exe --version failed: $bv" }
        Ok $bv
    } finally {
        Set-OrRemoveEnv 'INCLUDE' $oldInc   $hadInc
        Set-OrRemoveEnv 'LIB'     $oldLib   $hadLib
        Set-OrRemoveEnv 'PATH'    $oldPath  $hadPath
        Set-OrRemoveEnv 'LINK'    $oldLink  $hadLink
        Set-OrRemoveEnv '_LINK_'  $oldULink $hadULink
    }
}

Step 'Environment ready'
Write-Host ''
Write-Host "  PowerShell : . $(Join-Path $Win 'env.ps1')"
Write-Host "  Git Bash   : source target/win/env.sh"
Write-Host "  then       : .\scripts\bloodshot.cmd help"
Write-Host ''
