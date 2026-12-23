@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "APP_NAME=ImageToWord"
set "SPEC_FILE=ImageToWord.spec"
set "ICON_FILE=assets\branding\app_icon.ico"
set "DIST_DIR=dist\%APP_NAME%"
set "BACKUP_DIR=%TEMP%\%APP_NAME%_build_backup_%RANDOM%_%RANDOM%"
set "HAS_BACKUP=0"

cls
echo ============================================================
echo   %APP_NAME% - Release Builder ^(SAFE / WORD-INDEPENDENT^)
echo ============================================================
echo.

REM ============================================================
REM 1. CHECK PYTHON PACKAGES
REM ============================================================
echo [1/9] Checking Python packages...
python -c "import importlib.util,sys; pkgs=['PyInstaller','customtkinter','paddle','paddleocr','paddlex','torch','cv2','pypdfium2','docx','lxml']; missing=[p for p in pkgs if importlib.util.find_spec(p) is None]; print('Missing: '+', '.join(missing)) if missing else print('Package check: OK'); sys.exit(1 if missing else 0)"
if errorlevel 1 goto :fail

REM ============================================================
REM 2. CHECK PROJECT FILES / MODELS / ICON
REM ============================================================
echo.
echo [2/9] Checking required project files...
if not exist "app.py" (
    echo [ERROR] app.py not found.
    goto :fail
)
if not exist "%SPEC_FILE%" (
    echo [ERROR] %SPEC_FILE% not found.
    goto :fail
)
if not exist "%ICON_FILE%" (
    echo [ERROR] App icon not found:
    echo         %ICON_FILE%
    goto :fail
)
if not exist "src\reconstruction\omml_math.py" (
    echo [ERROR] src\reconstruction\omml_math.py not found.
    goto :fail
)
if not exist "models\vietocr\vgg_transformer.pth" (
    echo [ERROR] models\vietocr\vgg_transformer.pth not found.
    goto :fail
)
if not exist "models\paddlex\official_models\PP-DocLayout_plus-L" (
    echo [ERROR] PP-DocLayout_plus-L model directory not found.
    goto :fail
)
if not exist "models\paddlex\official_models\PP-FormulaNet_plus-S" (
    echo [ERROR] PP-FormulaNet_plus-S model directory not found.
    goto :fail
)

REM ============================================================
REM 3. VERIFY NATIVE OMML WITHOUT WORD / XSL
REM ============================================================
echo.
echo [3/9] Verifying V13 OCR/OMML regression checks...
set "IMGTOWORD_OMML_BACKEND=builtin"
python -m compileall -q main.py src app_gui
if errorlevel 1 goto :fail
python self_test_v13.py
if errorlevel 1 goto :fail
echo Native OMML: OK - Microsoft Word/MML2OMML.XSL not required

REM ============================================================
REM 4. VERIFY ICON IS ACTUALLY USED BY PYINSTALLER SPEC
REM ============================================================
echo.
echo [4/9] Checking icon configuration in %SPEC_FILE%...
findstr /I /C:"app_icon.ico" "%SPEC_FILE%" >nul
if errorlevel 1 (
    echo [ERROR] %SPEC_FILE% does not reference app_icon.ico.
    echo.
    echo         Add this inside EXE^(...^):
    echo         icon='assets/branding/app_icon.ico',
    goto :fail
)
echo Icon configuration: OK

REM ============================================================
REM 5. BACKUP USER DATA FROM OLD DIST
REM    LocalAppData settings are NOT touched by this builder.
REM ============================================================
echo.
echo [5/9] Backing up existing user data...
if exist "%DIST_DIR%" (
    mkdir "%BACKUP_DIR%" >nul 2>&1

    for %%D in (received output_app input output) do (
        if exist "%DIST_DIR%\%%D" (
            xcopy /E /I /Y /Q "%DIST_DIR%\%%D" "%BACKUP_DIR%\%%D" >nul
            set "HAS_BACKUP=1"
        )
    )

    if exist "%DIST_DIR%\user_settings.json" (
        copy /Y "%DIST_DIR%\user_settings.json" "%BACKUP_DIR%\user_settings.json" >nul
        set "HAS_BACKUP=1"
    )

    if exist "%DIST_DIR%\config\user_settings.json" (
        if not exist "%BACKUP_DIR%\config" mkdir "%BACKUP_DIR%\config" >nul 2>&1
        copy /Y "%DIST_DIR%\config\user_settings.json" "%BACKUP_DIR%\config\user_settings.json" >nul
        set "HAS_BACKUP=1"
    )
)

if "%HAS_BACKUP%"=="1" (
    echo Existing output/settings backed up temporarily.
) else (
    echo No previous portable user data found.
)

REM ============================================================
REM 6. CLEAN + BUILD
REM ============================================================
echo.
echo [6/9] Cleaning previous build...
if exist "build" rmdir /s /q "build"
if exist "%DIST_DIR%" rmdir /s /q "%DIST_DIR%"

echo.
echo Building RELEASE version with console disabled...
set "IMGTOWORD_CONSOLE=0"
python -m PyInstaller --noconfirm --clean "%SPEC_FILE%"
if errorlevel 1 goto :fail_restore

REM ============================================================
REM 7. COPY EXTERNAL RESOURCES
REM ============================================================
echo.
echo [7/9] Copying external resources...
if not exist "%DIST_DIR%" (
    echo [ERROR] Build output directory was not created: %DIST_DIR%
    goto :fail_restore
)

xcopy /E /I /Y /Q "models" "%DIST_DIR%\models" >nul
if errorlevel 1 (
    echo [ERROR] Failed to copy models.
    goto :fail_restore
)

if exist "assets" (
    xcopy /E /I /Y /Q "assets" "%DIST_DIR%\assets" >nul
    if errorlevel 1 (
        echo [ERROR] Failed to copy assets.
        goto :fail_restore
    )
)

if exist "config" (
    xcopy /E /I /Y /Q "config" "%DIST_DIR%\config" >nul
    if errorlevel 1 (
        echo [ERROR] Failed to copy config.
        goto :fail_restore
    )
)

for %%D in (received output_app input output) do (
    if not exist "%DIST_DIR%\%%D" mkdir "%DIST_DIR%\%%D" >nul 2>&1
)

REM ============================================================
REM 8. RESTORE PREVIOUS USER DATA
REM ============================================================
echo.
echo [8/9] Restoring previous user data...
if "%HAS_BACKUP%"=="1" (
    for %%D in (received output_app input output) do (
        if exist "%BACKUP_DIR%\%%D" xcopy /E /I /Y /Q "%BACKUP_DIR%\%%D" "%DIST_DIR%\%%D" >nul
    )

    if exist "%BACKUP_DIR%\user_settings.json" copy /Y "%BACKUP_DIR%\user_settings.json" "%DIST_DIR%\user_settings.json" >nul

    if exist "%BACKUP_DIR%\config\user_settings.json" (
        if not exist "%DIST_DIR%\config" mkdir "%DIST_DIR%\config" >nul 2>&1
        copy /Y "%BACKUP_DIR%\config\user_settings.json" "%DIST_DIR%\config\user_settings.json" >nul
    )

    echo Previous portable data restored.
) else (
    echo Nothing to restore.
)

if exist "%BACKUP_DIR%" rmdir /s /q "%BACKUP_DIR%"

REM ============================================================
REM 9. VERIFY FINAL BUILD
REM ============================================================
echo.
echo [9/9] Verifying build...
if not exist "%DIST_DIR%\%APP_NAME%.exe" (
    echo [ERROR] %APP_NAME%.exe was not created.
    goto :fail
)

set "MKL_FOUND="
for /r "%DIST_DIR%" %%F in (mklml.dll) do set "MKL_FOUND=1"
if not defined MKL_FOUND (
    echo [ERROR] mklml.dll was not found in the release bundle.
    goto :fail
)

if not exist "%DIST_DIR%\models\vietocr\vgg_transformer.pth" (
    echo [ERROR] VietOCR model was not copied.
    goto :fail
)
if not exist "%DIST_DIR%\models\paddlex\official_models\PP-DocLayout_plus-L" (
    echo [ERROR] Layout model was not copied.
    goto :fail
)
if not exist "%DIST_DIR%\models\paddlex\official_models\PP-FormulaNet_plus-S" (
    echo [ERROR] Formula model was not copied.
    goto :fail
)
if not exist "%DIST_DIR%\assets\branding\app_icon.ico" (
    echo [ERROR] App icon was not copied into the release bundle.
    goto :fail
)

> "%DIST_DIR%\BUILD_INFO.txt" (
    echo %APP_NAME% Release
    echo Built: %DATE% %TIME%
    echo Mode: release / windowed
    echo Equation backend: built-in native OMML
    echo Microsoft Word required: NO
    echo MML2OMML.XSL required: NO
    echo Icon: assets\branding\app_icon.ico
)

echo.
echo ============================================================
echo   BUILD SUCCESS - RELEASE
echo   %DIST_DIR%\%APP_NAME%.exe
echo ============================================================
echo.
echo NOTE:
echo   - The app does NOT require Microsoft Word to generate DOCX equations.
echo   - MML2OMML.XSL is NOT required or copied.
echo   - Windows executables must keep the .exe extension.
echo   - API profiles saved in %%LOCALAPPDATA%%\ImageToWord are not deleted
echo     when rebuilding.
echo   - Portable output folders from the previous dist were preserved.
echo.
pause
exit /b 0

:fail_restore
echo.
echo [SAFE MODE] Build failed. Restoring previous portable data if possible...
if not exist "%DIST_DIR%" mkdir "%DIST_DIR%" >nul 2>&1
if "%HAS_BACKUP%"=="1" (
    for %%D in (received output_app input output) do (
        if exist "%BACKUP_DIR%\%%D" xcopy /E /I /Y /Q "%BACKUP_DIR%\%%D" "%DIST_DIR%\%%D" >nul
    )
    if exist "%BACKUP_DIR%\user_settings.json" copy /Y "%BACKUP_DIR%\user_settings.json" "%DIST_DIR%\user_settings.json" >nul
    if exist "%BACKUP_DIR%\config\user_settings.json" (
        if not exist "%DIST_DIR%\config" mkdir "%DIST_DIR%\config" >nul 2>&1
        copy /Y "%BACKUP_DIR%\config\user_settings.json" "%DIST_DIR%\config\user_settings.json" >nul
    )
)
if exist "%BACKUP_DIR%" rmdir /s /q "%BACKUP_DIR%"
goto :fail

:fail
if exist "%BACKUP_DIR%" rmdir /s /q "%BACKUP_DIR%" >nul 2>&1
echo.
echo ============================================================
echo   BUILD FAILED
echo ============================================================
echo.
pause
exit /b 1
