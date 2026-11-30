@echo off
REM  OKX funding-carry desk (Nexus Carry) - double-click this to start.
REM
REM  It does the whole start: finds a Python, brings the dependencies up
REM  to date, runs the safety tests, starts the desk and opens it in your
REM  browser at http://127.0.0.1:8050 (Nexus keeps 8000).
REM
REM  It does NOT change the version of the code on this machine: a
REM  `git pull`, run deliberately by whoever maintains it, does that.
REM
REM  Two rules it will not bend:
REM
REM    * It never starts the desk on a failing test suite. That rule is
REM      what keeps a bad build away from a live account.
REM
REM    * It never leaves you with a black window. If the dependency check
REM      cannot reach the internet it warns and carries on with what is
REM      already installed. Only a fault that would make trading WRONG
REM      stops the start.
REM
REM  Every coin starts OFF. Nothing trades until you switch a coin to
REM  LIVE on the desk and type LIVE BTC / LIVE ETH to confirm.
REM
REM  Plain ASCII on purpose: the default console code page turns anything
REM  else into mojibake in the one message that matters.

setlocal
title OKX carry desk
cd /d "%~dp0"
color 0F

echo.
echo   =====================================================
echo     OKX carry desk - starting up
echo   =====================================================
echo.

REM --- 1. Python -------------------------------------------------------
REM  The launcher by exact version first, then any Python 3, then plain
REM  "python" (a conda or venv prompt). A bare "import sys" tells a real
REM  interpreter from the Microsoft Store stub, which runs nothing.
set "PY="
py -3.11 -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY=py -3.11"
if not defined PY (
  py -3.13 -c "import sys" >nul 2>&1
  if not errorlevel 1 set "PY=py -3.13"
)
if not defined PY (
  py -3.14 -c "import sys" >nul 2>&1
  if not errorlevel 1 set "PY=py -3.14"
)
if not defined PY (
  py -3 -c "import sys" >nul 2>&1
  if not errorlevel 1 set "PY=py -3"
)
if not defined PY (
  python -c "import sys" >nul 2>&1
  if not errorlevel 1 set "PY=python"
)
if not defined PY (
  echo   [X] No Python was found on this machine.
  echo.
  echo       Install Python 3.11 or newer, 64-bit, from python.org and
  echo       tick "Add python.exe to PATH" during the install.
  echo.
  pause
  exit /b 1
)
echo   Using Python: %PY%

REM  64-bit, and 3.11 or newer. chr(80) is "P": no quote character inside
REM  the quoted argument, because cmd would end the argument on it.
%PY% -c "import struct,sys;sys.exit(0 if struct.calcsize(chr(80))*8==64 else 1)" >nul 2>&1
if errorlevel 1 (
  echo   [X] This machine's Python is 32-bit. Install Python 3.11 or
  echo       newer, 64-bit, from python.org and run this again.
  echo.
  pause
  exit /b 1
)
%PY% -c "import sys;sys.exit(0 if sys.version_info[:2]>=(3,11) else 1)" >nul 2>&1
if errorlevel 1 (
  echo   [X] This Python is older than 3.11. Install Python 3.11 or newer.
  echo.
  pause
  exit /b 1
)

REM --- 2. Settings --------------------------------------------------------
REM  Keys live in .env and nowhere else. On the first run it is created
REM  from the example, with no keys: the desk then shows the market and
REM  the paper book, and refuses every order.
if not exist .env (
  echo   [i] First run: creating .env from the example. Put your keys in
  echo       it ^(see README^) - without them nothing can trade.
  copy /y .env.example .env >nul
)

REM --- 3. Dependencies --------------------------------------------------
echo   Checking dependencies...
%PY% -m pip install --quiet --disable-pip-version-check --no-warn-script-location -r requirements.txt >nul 2>&1
if errorlevel 1 (
  %PY% -c "import flask, dotenv, psycopg, requests" >nul 2>&1
  if errorlevel 1 (
    echo   [X] The dependencies are not installed and could not be
    echo       fetched. Check this machine's internet connection and
    echo       run this again.
    pause
    exit /b 1
  )
  echo   [!] Could not check for newer dependencies - the ones already
  echo       installed are complete, so carrying on.
)

REM --- 4. The safety tests ---------------------------------------------
echo   Running the safety tests...
%PY% -m pytest tests -q
if errorlevel 1 (
  echo.
  echo   [X] THE SAFETY TESTS FAILED. The desk has NOT been started.
  echo.
  echo       If this machine was updated recently, the fault most likely
  echo       arrived with that update - go back to the version it had
  echo       before. Do not trade on this build. Send the lines above to
  echo       whoever maintains it.
  echo.
  pause
  exit /b 1
)

REM --- 5. Go ------------------------------------------------------------
echo.
echo   All checks passed. Starting the desk at http://127.0.0.1:8050
echo   Every coin starts OFF. Leave this window open - closing it stops
echo   the desk. Our working orders are cancelled on the way out;
echo   positions stay on OKX, hedged.
echo.
%PY% start.py

echo.
echo   The desk has stopped. Any positions you had are still on OKX;
echo   open the OKX app or website to see them.
pause
