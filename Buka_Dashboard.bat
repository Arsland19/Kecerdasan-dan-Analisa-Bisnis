@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [INFO] Virtual environment belum ditemukan. Membuat .venv...
    py -3 -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Gagal membuat virtual environment. Pastikan Python sudah terpasang.
        pause
        exit /b 1
    )
)

set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"

"%PYTHON_EXE%" -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Menginstal library dashboard. Proses ini hanya diperlukan saat pertama kali...
    "%PYTHON_EXE%" -m pip install --upgrade pip
    "%PYTHON_EXE%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Instalasi library gagal. Periksa koneksi internet lalu coba lagi.
        pause
        exit /b 1
    )
)

echo [INFO] Menjalankan Bike Sharing Dashboard...
"%PYTHON_EXE%" -m streamlit run app.py
pause
