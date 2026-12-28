@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul && (
    py -3 "%~dp0fix_dsdur_onnx.py" --restore %*
    goto :done
)
where python >nul 2>nul && (
    python "%~dp0fix_dsdur_onnx.py" --restore %*
    goto :done
)
echo [错误] 未检测到 Python 3，请先安装 Python 3.10+ 并添加到 PATH。
:done
pause
