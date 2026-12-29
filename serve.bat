@echo off
setlocal
REM ==========================================================================
REM  Generative AI Engineering - jalankan kursus lewat http://localhost
REM  Kenapa? Semua halaman bisa dibuka langsung (file://), KECUALI embed
REM  YouTube yang butuh origin http. Script ini menyalakan server statis
REM  bawaan Python (hanya bisa diakses dari komputer ini: 127.0.0.1).
REM  Hentikan server dengan Ctrl+C. Port lain: serve.bat 8080
REM ==========================================================================
cd /d "%~dp0"
set "PORT=8000"
if not "%~1"=="" set "PORT=%~1"

set "PY="
where python >nul 2>nul && set "PY=python"
if not defined PY (where py >nul 2>nul && set "PY=py -3")
if not defined PY goto nopython

echo Menyalakan server di http://localhost:%PORT%/index.html  (Ctrl+C untuk berhenti)
start "" /min cmd /c "timeout /t 2 /nobreak >nul & start http://localhost:%PORT%/index.html"
%PY% -m http.server %PORT% --bind 127.0.0.1
if errorlevel 1 echo Port %PORT% mungkin sedang dipakai. Coba: serve.bat 8080
goto end

:nopython
echo Python tidak ditemukan di PATH.
echo Buka index.html langsung (mode file://): semua fitur jalan kecuali embed YouTube
echo (video tetap bisa dibuka di tab baru lewat tombolnya).

:end
pause
endlocal
