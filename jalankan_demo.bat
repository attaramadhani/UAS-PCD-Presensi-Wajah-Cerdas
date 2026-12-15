@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Presensi Wajah Cerdas PCD - Kelompok 5
set "OPENCV_LOG_LEVEL=ERROR"

rem ==== Pengaturan ====
set "PYVER=3.15.0"
set "PORTABLE_DIR=%~dp0python_portable"
set "PORTABLE=%PORTABLE_DIR%\python.exe"
set "EMBED_URL=https://www.python.org/ftp/python/%PYVER%/python-%PYVER%-embed-amd64.zip"
set "GETPIP_URL=https://bootstrap.pypa.io/get-pip.py"
set "CEK_LIB=import streamlit, cv2, sklearn, pandas, numpy, matplotlib, PIL, joblib, openpyxl"
set "PY="

echo ==========================================================
echo   APLIKASI PRESENSI WAJAH CERDAS PCD - KELOMPOK 5
echo ==========================================================
echo.
echo [1/3] Memeriksa Python...

rem --- 1. Python portabel di dalam folder proyek (utama, tanpa internet) ---
if not exist "%PORTABLE%" goto :cek_sistem
"%PORTABLE%" -c "%CEK_LIB%" >nul 2>&1
if errorlevel 1 goto :portabel_rusak
set "PY=%PORTABLE%"
set "PYTHONNOUSERSITE=1"
echo       OK - memakai Python portabel di folder proyek.
goto :jalankan

:portabel_rusak
echo       Python portabel ditemukan, tetapi library-nya belum lengkap.
echo       Mencoba melengkapi library, butuh internet...
call :pasang_lib_portabel
if errorlevel 1 goto :gagal
set "PY=%PORTABLE%"
set "PYTHONNOUSERSITE=1"
goto :jalankan

rem --- 2. Python yang sudah terpasang di laptop ---
:cek_sistem
echo       Python portabel tidak ada di folder proyek.
call :cari_python_sistem
if not defined PY goto :tanpa_python

echo       Python terpasang ditemukan: %PY%
"%PY%" -c "%CEK_LIB%" >nul 2>&1
if errorlevel 1 goto :lib_sistem_kurang
echo       OK - semua library sudah ada.
goto :jalankan

:lib_sistem_kurang
echo.
echo       Library aplikasi belum lengkap di Python laptop ini.
echo.
echo       [1] Unduh Python portabel ke folder proyek  (disarankan, sekitar 300 MB)
echo       [2] Pasang library ke Python laptop ini     (pip install)
echo       [3] Batal
choice /c 123 /n /m "      Pilih 1, 2, atau 3: "
if errorlevel 3 goto :batal
if errorlevel 2 goto :pasang_lib_sistem
goto :unduh_portabel

:pasang_lib_sistem
echo.
echo [2/3] Memasang library ke Python laptop ini...
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto :gagal
"%PY%" -c "%CEK_LIB%" >nul 2>&1
if errorlevel 1 goto :gagal
goto :jalankan

rem --- 3. Belum ada Python sama sekali ---
:tanpa_python
echo.
echo       Python belum terpasang di laptop ini.
echo.
echo       [1] Unduh Python portabel otomatis ke folder proyek
echo           (sekitar 300 MB, tidak perlu hak admin, tidak mengubah sistem)
echo       [2] Buka halaman unduh python.org untuk instal manual
echo       [3] Batal
choice /c 123 /n /m "      Pilih 1, 2, atau 3: "
if errorlevel 3 goto :batal
if errorlevel 2 goto :buka_pythonorg
goto :unduh_portabel

:buka_pythonorg
start "" "https://www.python.org/downloads/windows/"
echo.
echo       Setelah instal, centang "Add python.exe to PATH",
echo       lalu jalankan file ini lagi.
goto :selesai

:unduh_portabel
echo.
echo [2/3] Menyiapkan Python portabel %PYVER%... mohon tunggu, butuh internet.
if not exist "%PORTABLE_DIR%" mkdir "%PORTABLE_DIR%"
echo       - Mengunduh Python...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol='Tls12'; Invoke-WebRequest -UseBasicParsing '%EMBED_URL%' -OutFile '%TEMP%\py_embed_pcd.zip'; Expand-Archive -Force '%TEMP%\py_embed_pcd.zip' '%PORTABLE_DIR%'; Remove-Item '%TEMP%\py_embed_pcd.zip'"
if not exist "%PORTABLE%" goto :gagal
rem Aktifkan site-packages pada Python embeddable
> "%PORTABLE_DIR%\python315._pth" (
  echo python315.zip
  echo .
  echo Lib\site-packages
  echo ..
  echo import site
)
call :pasang_lib_portabel
if errorlevel 1 goto :gagal
set "PY=%PORTABLE%"
set "PYTHONNOUSERSITE=1"
goto :jalankan

rem ==== Menjalankan aplikasi ====
:jalankan
echo.
echo [3/3] Menjalankan aplikasi...
echo       Browser akan terbuka otomatis di http://localhost:8501
echo       Jangan tutup jendela ini selama aplikasi dipakai.
echo.
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 5; Start-Process 'http://localhost:8501'"
"%PY%" -m streamlit run app.py --server.headless true --server.port 8501 --browser.gatherUsageStats false
goto :selesai

rem ==== Subrutin ====
:cari_python_sistem
rem Cek "py" launcher dulu, lalu "python". Alias Microsoft Store akan gagal di sini.
for /f "delims=" %%P in ('py -3 -c "import sys; print(sys.executable)" 2^>nul') do set "PY=%%P"
if defined PY goto :eof
for /f "delims=" %%P in ('python -c "import sys; print(sys.executable)" 2^>nul') do set "PY=%%P"
goto :eof

:pasang_lib_portabel
set "PYTHONNOUSERSITE=1"
"%PORTABLE%" -m pip --version >nul 2>&1
if not errorlevel 1 goto :pip_siap
echo       - Memasang pip...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol='Tls12'; Invoke-WebRequest -UseBasicParsing '%GETPIP_URL%' -OutFile '%PORTABLE_DIR%\get-pip.py'"
"%PORTABLE%" "%PORTABLE_DIR%\get-pip.py" --no-warn-script-location
if errorlevel 1 exit /b 1
del "%PORTABLE_DIR%\get-pip.py" >nul 2>&1
:pip_siap
echo       - Memasang library aplikasi, versi sama dengan saat pengujian...
"%PORTABLE%" -m pip install --no-warn-script-location -r requirements-lock.txt
if errorlevel 1 exit /b 1
"%PORTABLE%" -c "%CEK_LIB%" >nul 2>&1
if errorlevel 1 exit /b 1
echo       OK - Python portabel siap.
exit /b 0

:gagal
echo.
echo       GAGAL menyiapkan Python atau library.
echo       Periksa koneksi internet, lalu jalankan file ini lagi.
goto :selesai

:batal
echo.
echo       Dibatalkan.

:selesai
echo.
pause
endlocal
