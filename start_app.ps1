Start-Process -FilePath "livekit-server" -ArgumentList "--dev"
Start-Sleep -Seconds 2
Start-Process -FilePath "powershell" -ArgumentList "-NoExit", "-Command", "cd backend; uv run python src/agent.py dev"
Start-Process -FilePath "powershell" -ArgumentList "-NoExit", "-Command", "cd frontend; pnpm dev"
