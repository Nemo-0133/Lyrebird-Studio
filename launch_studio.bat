@echo off
title Lyrebird Studio (Open-Core)
cd /d "%~dp0"
python lyrebird_studio_ui.py
if errorlevel 1 pause
