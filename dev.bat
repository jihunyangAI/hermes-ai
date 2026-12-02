@echo off
REM 개발 모드: 엔진 자동 재시작 + Vite 개발 서버(http://127.0.0.1:5173)
chcp 65001 >nul
cd /d "%~dp0"
start "Hermes engine" cmd /k "cd backend && uv run uvicorn app.main:app --host 127.0.0.1 --port 8765 --reload --reload-dir app --reload-dir ../templates --reload-dir ../registry"
cd frontend && npm run dev
