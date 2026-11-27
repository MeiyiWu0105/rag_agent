@echo off
setlocal
cd /d "%~dp0"
if exist "%~dp0RAG.exe" (
    if "%~1"=="" ("%~dp0RAG.exe" toggle) else ("%~dp0RAG.exe" %*)
) else (
    if not exist "%~dp0.venv\Scripts\python.exe" (
        echo ERROR: RAG.exe or project Python environment is missing.
        pause
        exit /b 1
    )
    if "%~1"=="" ("%~dp0.venv\Scripts\python.exe" "%~dp0rag_launcher.py" toggle) else ("%~dp0.venv\Scripts\python.exe" "%~dp0rag_launcher.py" %*)
)
if errorlevel 1 (
    if "%~1"=="" pause
    exit /b 1
)
endlocal
