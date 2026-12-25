@echo off
rem Windows entry point for scripts/bloodshot. Git for Windows runs the wrapper itself.
rem
rem   scripts\bloodshot.cmd help
rem   scripts\bloodshot.cmd project init clip.mp4 -o cut.json --rate 60 --size 1920x1080
rem   scripts\bloodshot.cmd project render cut.json -o cut.mp4
rem
rem Set BLOOD_BASH when Git Bash lives outside the usual install directories. The wrapper
rem sources target\win\env.sh and resolves clang and blood-0.0.23 itself.
setlocal EnableExtensions DisableDelayedExpansion
set "BLOODSHOT=%~dp0bloodshot"
set "BASH=%BLOOD_BASH%"
if not defined BASH if exist "%ProgramFiles%\Git\bin\bash.exe" set "BASH=%ProgramFiles%\Git\bin\bash.exe"
if not defined BASH if exist "%ProgramFiles(x86)%\Git\bin\bash.exe" set "BASH=%ProgramFiles(x86)%\Git\bin\bash.exe"
if not defined BASH if exist "%LocalAppData%\Programs\Git\bin\bash.exe" set "BASH=%LocalAppData%\Programs\Git\bin\bash.exe"
if not defined BASH for %%B in (bash.exe) do if not defined BASH set "BASH=%%~$PATH:B"
if not defined BASH (
  echo bloodshot: Git Bash not found; set BLOOD_BASH to bash.exe, as installed by Git for Windows>&2
  exit /b 1
)
rem A CRLF checkout stops bash before the wrapper can report anything useful.
"%BASH%" --noprofile --norc -c "if grep -qU $'\r' \"$1\"; then printf 'bloodshot: %s has CRLF line endings; run: git config core.autocrlf input, then check out scripts/ again\n' \"$1\" >&2; exit 1; fi" bloodshot-crlf "%BLOODSHOT%"
if errorlevel 1 exit /b 1
"%BASH%" --noprofile --norc "%BLOODSHOT%" %*
exit /b %ERRORLEVEL%
