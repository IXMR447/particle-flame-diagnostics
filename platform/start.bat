@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在启动颗粒-火焰耦合诊断平台...
echo.
python server.py
pause
