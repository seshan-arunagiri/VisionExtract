@echo off
echo Starting VisionExtract...
start "Backend" cmd /k "cd Z:\VisionExtract && venv\Scripts\activate && python backend/app.py"
timeout /t 8 /nobreak
start "Frontend" cmd /k "cd Z:\VisionExtract\frontend && npm start"
echo VisionExtract launched!
echo Backend  → http://localhost:5000
echo Frontend → http://localhost:3000