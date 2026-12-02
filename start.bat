@echo off
REM 헤르메스 실행: 엔진(127.0.0.1:8765)을 켜고 브라우저를 연다.
chcp 65001 >nul
cd /d "%~dp0"
where uv >nul 2>nul || (echo [헤르메스] uv가 필요합니다: winget install astral-sh.uv & pause & exit /b 1)
if not exist frontend\dist\index.html (
  echo [헤르메스] 화면을 처음 빌드합니다...
  pushd frontend && call npm install && call npm run build && popd
)
echo [헤르메스] 엔진 시작: http://127.0.0.1:8765  (종료: Ctrl+C)
start "" cmd /c "timeout /t 4 >nul & start http://127.0.0.1:8765"
cd backend
uv run --frozen uvicorn app.main:app --host 127.0.0.1 --port 8765
