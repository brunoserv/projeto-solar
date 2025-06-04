@echo off
REM Navega para a pasta 'modelos' relativa a este script
cd /d "%~dp0modelos"
echo Executando previsão solar com modelo híbrido...
python executar_previsao_solar.py
pause
