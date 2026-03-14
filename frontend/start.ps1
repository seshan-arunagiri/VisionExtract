# ── VisionExtract Launcher ──────────────────────────
Write-Host "🚀 Starting VisionExtract..." -ForegroundColor Cyan

# Start Backend
Write-Host "🔄 Starting Flask Backend..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "cd Z:\VisionExtract; .\venv\Scripts\activate; python backend/app.py"
)

# Wait for backend to load
Write-Host "⏳ Waiting for backend to load..." -ForegroundColor Yellow
Start-Sleep -Seconds 8

# Start Frontend
Write-Host "🔄 Starting React Frontend..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "cd Z:\VisionExtract\frontend; npm start"
)

Write-Host ""
Write-Host "✅ VisionExtract is starting up!" -ForegroundColor Green
Write-Host "📡 Backend  → http://localhost:5000" -ForegroundColor Cyan
Write-Host "🌐 Frontend → http://localhost:3000" -ForegroundColor Cyan
Write-Host ""
Write-Host "Press any key to exit this launcher..." -ForegroundColor Gray
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")