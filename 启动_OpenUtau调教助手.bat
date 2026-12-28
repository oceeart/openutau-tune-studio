@echo off
chcp 65001 >nul
cd /d "%~dp0"
title OU-Tune Studio
where py >nul 2>nul && (
    py -3 "%~dp0server.py" %*
    goto :done
)
where python >nul 2>nul && (
    python "%~dp0server.py" %*
    goto :done
)
echo [错误] 未检测到 Python 3，请先安装 Python 3.10+ 并添加到 PATH。
pause
exit /b 1
:done
if errorlevel 1 pause
