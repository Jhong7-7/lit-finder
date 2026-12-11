@echo off
title lit-finder
cd /d "D:\litfinder"
rem kill stale instance on 8501 so the newest code always loads
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8501" ^| findstr "LISTENING"') do taskkill /f /pid %%a >nul 2>&1
".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501
pause
