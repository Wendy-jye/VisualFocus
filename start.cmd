@echo off
setlocal
cd /d "%~dp0"
if exist "start.local.cmd" call "start.local.cmd"
if not defined VF_PYTHON set "VF_PYTHON=python"
"%VF_PYTHON%" -B -m streamlit run app.py --server.address 127.0.0.1 --server.port 8517 --server.headless true --server.runOnSave true --browser.gatherUsageStats false
