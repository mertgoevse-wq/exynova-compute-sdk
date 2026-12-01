@echo off
setlocal
set "ROOT=%~dp0.."
python "%ROOT%\apps\cli\exynova_cli.py" %*
