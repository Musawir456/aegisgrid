@echo off
cd /d "%~dp0"
echo Installing packages, please wait...
pip install -r requirements.txt
echo Starting AegisGrid...
streamlit run app.py
pause
