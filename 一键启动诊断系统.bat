@echo off
chcp 65001
echo 正在启动 VMD-CNN-LSTM 故障诊断系统...
echo 请勿关闭此窗口，直到 MATLAB 完全启动。

cd /d "%~dp0\(故障诊断)VMD-CNN-LSTM在滚动轴承故障诊断\414-OCSSA-VMD-cnnbilstm轴承诊断\AppFunctions"

if errorlevel 1 (
    echo 错误：找不到目标目录。请检查文件夹结构。
    pause
    exit /b
)

echo 当前目录: %CD%
echo 正在调用 MATLAB...

matlab -nosplash -nodesktop -r "try, start_gui; catch e, disp(e.message); end;"

echo 启动命令已发送。
pause