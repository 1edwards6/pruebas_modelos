@echo off
setlocal
cd /d "%~dp0"
title ImageLab - Comparador de modelos

set "VENV_PY=%CD%\.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo [1/3] Creando entorno virtual con Python 3.14...
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3.14 -m venv .venv
    ) else (
        echo No se encontro el lanzador py de Windows.
        echo Instala Python 3.14 o crea manualmente el entorno .venv.
        pause
        exit /b 1
    )
    if errorlevel 1 (
        echo No fue posible crear el entorno con Python 3.14.
        pause
        exit /b 1
    )
)

if not exist ".venv\.dependencias_instaladas" (
    echo [2/3] Instalando dependencias. Esto solo se hace la primera vez...
    "%VENV_PY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Hubo un problema instalando las dependencias.
        pause
        exit /b 1
    )
    type nul > ".venv\.dependencias_instaladas"
) else (
    echo [2/3] Dependencias verificadas.
)

echo [3/3] Iniciando el servidor local...
start "ImageLab - servidor local" /min "%VENV_PY%" -m uvicorn main:app --host 127.0.0.1 --port 8000

powershell -NoProfile -ExecutionPolicy Bypass -Command "$url='http://127.0.0.1:8000/api/health'; $ready=$false; for($i=0; $i -lt 60; $i++){ try { $r=Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 2; if($r.StatusCode -eq 200){$ready=$true; break} } catch {} ; Start-Sleep -Milliseconds 500 }; if($ready){Start-Process 'http://127.0.0.1:8000'} else {Write-Host 'No se pudo iniciar en el puerto 8000. Puede que ya este ocupado.' -ForegroundColor Red; exit 1}"
if errorlevel 1 (
    echo Revisa si otro programa esta usando el puerto 8000.
    pause
)
endlocal
