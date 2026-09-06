@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo ============================================================
echo  ImageToWord - Prepare local models for desktop release
echo ============================================================
echo.

if not exist "models\vietocr" mkdir "models\vietocr"
if not exist "models\paddlex\official_models" mkdir "models\paddlex\official_models"

set "VIET_DST=%CD%\models\vietocr\vgg_transformer.pth"
if exist "%VIET_DST%" (
    echo [OK] VietOCR model already exists.
) else if exist "%TEMP%\vgg_transformer.pth" (
    echo [COPY] VietOCR from Windows Temp...
    copy /Y "%TEMP%\vgg_transformer.pth" "%VIET_DST%" >nul
) else if exist "%LOCALAPPDATA%\ImageToWord\models\vietocr\vgg_transformer.pth" (
    echo [COPY] VietOCR from stable user cache...
    copy /Y "%LOCALAPPDATA%\ImageToWord\models\vietocr\vgg_transformer.pth" "%VIET_DST%" >nul
) else if exist "lib\vietocr\weights\vgg_transformer.pth" (
    echo [COPY] VietOCR from project lib...
    copy /Y "lib\vietocr\weights\vgg_transformer.pth" "%VIET_DST%" >nul
) else (
    echo [WARN] vgg_transformer.pth was not found locally.
    echo        Run the app once with Internet, then run this script again.
)

set "PDX_SRC=%USERPROFILE%\.paddlex\official_models"
if defined PADDLE_PDX_CACHE_HOME set "PDX_SRC=%PADDLE_PDX_CACHE_HOME%\official_models"

for %%M in (PP-DocLayout_plus-L PP-FormulaNet_plus-S) do (
    if exist "models\paddlex\official_models\%%M" (
        echo [OK] PaddleX %%M already exists.
    ) else if exist "%PDX_SRC%\%%M" (
        echo [COPY] PaddleX %%M...
        xcopy /E /I /Y /Q "%PDX_SRC%\%%M" "models\paddlex\official_models\%%M" >nul
    ) else (
        echo [WARN] PaddleX %%M was not found in:
        echo        %PDX_SRC%\%%M
    )
)

echo.
echo Expected release model layout:
echo   models\vietocr\vgg_transformer.pth
echo   models\paddlex\official_models\PP-DocLayout_plus-L\...
echo   models\paddlex\official_models\PP-FormulaNet_plus-S\...
echo.
pause
