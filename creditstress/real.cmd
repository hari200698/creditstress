@echo off
setlocal
cd /d "%~dp0"
docker build -t creditstress:real . || exit /b 1
set "NAME=creditstress-real-%RANDOM%"
docker run --rm -d --name "%NAME%" -p 127.0.0.1:18091:8091 -v "%CD%\runs\real:/model:ro" creditstress:real || exit /b 1
powershell.exe -NoProfile -Command "for($i=0;$i -lt 30;$i++){try{Invoke-RestMethod http://127.0.0.1:18091/health -TimeoutSec 2;break}catch{Start-Sleep 1}}"
python parity.py http://127.0.0.1:18091
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" docker logs "%NAME%"
docker stop "%NAME%"
exit /b %RESULT%
