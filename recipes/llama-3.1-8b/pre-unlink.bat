@echo off
set "DEST=%PREFIX%\share\conda-model\llama-3.1-8b"
if exist "%DEST%\conda-model.json" del /Q "%DEST%\conda-model.json"
"%PREFIX%\python.exe" -m conda_model_runtime.gc --env-only "%PREFIX%" >NUL 2>NUL
exit /B 0
