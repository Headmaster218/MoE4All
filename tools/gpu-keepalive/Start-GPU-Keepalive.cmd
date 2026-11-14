@echo off
setlocal
chcp 65001 >nul
title MoE4All GPU Keepalive
echo MoE4All GPU 轻量保活 / Lightweight GPU keepalive
echo 默认只选择 RX 7900 XTX；每卡一个工作组，不改驱动频率设置。
echo Defaults to RX 7900 XTX only; one workgroup per GPU; no driver tuning.
echo.
echo P：暂停或继续 / Pause or resume
echo Q、Esc 或 Ctrl+C：退出 / Stop
echo 不再推理时请暂停或退出。Pause or stop when inference is finished.
echo.
"%~dp0MoE4All-GPU-Keepalive.exe" %*
set "keepalive_exit=%errorlevel%"
if not "%keepalive_exit%"=="0" pause
exit /b %keepalive_exit%
