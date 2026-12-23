# FIRELINE backend

See the project [README](../README.md) for full setup instructions, API routes,
model limitations, dataset statuses, and testing commands.

Run the API from this directory:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

The local grid simulation is an unvalidated prototype. It is not suitable for
operational or emergency-response decisions.