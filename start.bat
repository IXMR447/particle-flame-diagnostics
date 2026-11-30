@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist "platform\.venv\Scripts\python.exe" (
    echo [提示] 使用系统 Python；算法依赖可通过页面环境检测查看。
    python platform\server.py
    pause
    exit /b
)
echo 正在启动平台，浏览器打开 http://127.0.0.1:8765
echo 关闭本窗口即停止服务。
echo.
platform\.venv\Scripts\python.exe platform\server.py
pause
