@echo off
set "DEST=%PREFIX%\share\conda-model\gemma-2-27b"
if exist "%DEST%\conda-model.json" del /Q "%DEST%\conda-model.json"
"%PREFIX%\python.exe" -m conda_model_runtime.gc --env-only "%PREFIX%" >NUL 2>NUL
exit /B 0
