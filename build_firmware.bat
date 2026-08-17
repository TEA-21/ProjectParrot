@echo off
setlocal enabledelayedexpansion

echo ============================================================
echo   Project Parrot (ESP32 Edition) - Firmware Build Utility
echo ============================================================
echo.

:: 1. Check if idf.py is already available in PATH
where idf.py >nul 2>nul
if %errorlevel% equ 0 (
    echo [*] Found idf.py in active environment PATH.
    echo [*] Executing: idf.py set-target esp32 ^&^& idf.py build
    echo.
    call idf.py set-target esp32
    call idf.py build
    goto :done
)

:: 2. Check for standard ESP-IDF installation locations on Windows
set "ESP_IDF_FOUND=0"
set "POTENTIAL_PATHS=C:\Espressif\idf_cmd_init.bat C:\Espressif\frameworks\esp-idf\export.bat %USERPROFILE%\esp\esp-idf\export.bat D:\Espressif\idf_cmd_init.bat"

for %%P in (%POTENTIAL_PATHS%) do (
    if exist "%%P" (
        echo [*] Found ESP-IDF export script at: %%P
        echo [*] Initializing ESP-IDF environment...
        call "%%P"
        set "ESP_IDF_FOUND=1"
        goto :run_build
    )
)

:run_build
if "%ESP_IDF_FOUND%"=="1" (
    echo [*] Executing build...
    call idf.py set-target esp32
    call idf.py build
    goto :done
)

:: 3. If no ESP-IDF is found, provide clear environment setup instructions
echo [!] ESP-IDF (idf.py) was not detected in your active session.
echo.
echo To build with native ESP-IDF:
echo   1. Open the "ESP-IDF 5.x CMD / PowerShell" desktop shortcut installed by Espressif.
echo   2. Navigate to this directory: cd %~dp0
echo   3. Run: idf.py build
echo.
echo Alternatively, you can use the Arduino ESP32 fallback sketch in:
echo   .\ProjectParrot\ProjectParrot.ino
echo.

:done
echo ============================================================
echo   Firmware Build Script Finished
echo ============================================================
