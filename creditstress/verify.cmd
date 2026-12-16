@echo off
setlocal
cd /d "%~dp0"
docker info --format "{{.ServerVersion}}" || exit /b 1
if not exist fixture\model.json python check.py
if not exist fixture\model.json exit /b 1
docker build -t creditstress:local . || exit /b 1
set "MODEL=fixture"
if "%~1"=="" goto launch
set "MODEL=runs\run-%RANDOM%"
python risk.py "%~1" "%MODEL%" || exit /b 1
:launch
set "NAME=creditstress-check-%RANDOM%"
docker run --rm -d --name "%NAME%" -p 127.0.0.1:18091:8091 -v "%CD%\%MODEL%:/model:ro" creditstress:local || exit /b 1
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $url='http://127.0.0.1:18091'; for($i=0;$i -lt 30;$i++){try{$h=Invoke-RestMethod ($url+'/health') -TimeoutSec 2;break}catch{Start-Sleep 1}}; if($h.status -ne 'ok'){throw 'Health failed'}; $h; $body=ConvertTo-Json -InputObject @(@{loan_amnt=10000;annual_inc=60000;fico_range_low=690;dti=16;int_rate=12.4;inq_last_6mths=1}) -Compress; foreach($r in '/score','/monitor'){$v=Invoke-RestMethod ($url+$r) -Method Post -ContentType application/json -Body $body; if($v.version -ne $h.version){throw 'Version mismatch'}; if($r -eq '/score' -and $v.pd.Count -ne 1){throw 'Missing score'}; if($r -eq '/monitor' -and $v.rows -ne 1){throw 'Missing monitor'}; Write-Host $r PASS}"
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" docker logs "%NAME%"
docker stop "%NAME%"
exit /b %RESULT%
