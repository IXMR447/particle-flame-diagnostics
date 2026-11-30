@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo   颗粒-火焰耦合诊断平台 · 环境准备
echo ============================================
echo.

if exist "platform\.venv\Scripts\python.exe" (
    echo 检测到已存在的环境，跳过创建。
    goto install_deps
)

echo [1/3] 创建虚拟环境...
py -3.11 -m venv platform\.venv 2>nul
if not exist "platform\.venv\Scripts\python.exe" (
    python -m venv platform\.venv
)
if not exist "platform\.venv\Scripts\python.exe" (
    echo.
    echo [失败] 没找到可用的 Python，请先安装 Python 3.10 以上版本：
    echo        https://www.python.org/downloads/
    pause
    exit /b 1
)

:install_deps
echo [2/3] 升级 pip...
platform\.venv\Scripts\python.exe -m pip install -U pip -q

echo [3/3] 安装依赖（约 1 GB，可能需要 5-15 分钟）...
echo       先装 CPU 版 torch...
platform\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
    echo [提示] CPU 版安装失败，改用默认源重试...
    platform\.venv\Scripts\python.exe -m pip install torch torchvision
)

echo       再装其余依赖...
platform\.venv\Scripts\python.exe -m pip install -r requirements-base.txt
if errorlevel 1 (
    echo.
    echo [失败] 依赖安装失败，请检查网络后重试。
    pause
    exit /b 1
)

echo.
echo ============================================
echo   环境准备完成！现在可以双击 start.bat 启动
echo ============================================
pause
