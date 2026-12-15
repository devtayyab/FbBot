@echo off
cd /d "%~dp0"
set "CHROME=C:\Program Files\Google\Chrome\Application\chrome.exe"
if not exist "%CHROME%" set "CHROME=C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"

echo === Step 1/2: Normal Chrome Login for agent_2 (Hamza) ===
echo Sign in to Gmail + Facebook in the Chrome window that opens.
echo Once Facebook feed loads cleanly, CLOSE that Chrome window to continue.
if not exist "data\profiles\agent_2" mkdir "data\profiles\agent_2"
start "" /wait "%CHROME%" --user-data-dir="%~dp0data\profiles\agent_2" --no-first-run "https://www.facebook.com/"

echo.
echo === Step 2/2: Normal Chrome Login for agent_3 (Zain) ===
echo Sign in to Gmail + Facebook in the Chrome window that opens.
echo Once Facebook feed loads cleanly, CLOSE that Chrome window to finish.
if not exist "data\profiles\agent_3" mkdir "data\profiles\agent_3"
start "" /wait "%CHROME%" --user-data-dir="%~dp0data\profiles\agent_3" --no-first-run "https://www.facebook.com/"

echo.
echo Done! Both supporter profiles are saved in data\profiles\agent_2 and data\profiles\agent_3.
pause
