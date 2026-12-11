# Installing PulseLens on another PC

## What you need
- **Windows 10 or 11** (macOS/Linux also work, see the end)
- **Python 3.12** (3.10-3.13 should also work; 3.12 is the tested version)
- Internet access **once**, to download the Python packages (about 150 MB)
- A webcam (optional: the *Analyze a video* page works without one)

## Step 1: Install Python (skip if already installed)
1. Download Python 3.12 from <https://www.python.org/downloads/windows/>.
2. Run the installer and tick **"Add python.exe to PATH"** on the first screen.
3. Check it in PowerShell: `py --version` (or `python --version`).

## Step 2: Unzip
Right-click `PulseLens.zip` > **Extract All...**, for example to the Desktop.
You get a folder `PulseLens` containing `README.md`, `setup.bat`, `run_app.bat` and so on.

> Do not run the app from inside the zip preview: extract it first.

## Step 3: Set up (once, about 2-5 minutes)
Double-click **`setup.bat`** in the `PulseLens` folder.
It creates a private Python environment (`.venv`) inside the folder and installs everything.
When it says *Setup complete*, press a key to close it.

If Windows shows "Windows protected your PC", click **More info > Run anyway** (the script is plain text: right-click > Edit to read it).

## Step 4: Run
Double-click **`run_app.bat`**. A browser tab opens at <http://localhost:8501>.
Keep the black console window open while you use the app; close it to stop the app.

The first time you press *Start camera*, allow camera access if Windows asks
(*Settings > Privacy & security > Camera > Let desktop apps access your camera* must be **On**).

## Same steps in PowerShell (alternative)
Open PowerShell in the `PulseLens` folder (Shift + right-click inside the folder > *Open PowerShell window here*):

```powershell
py -3.12 -m venv .venv
```
```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```
```powershell
.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

If `py` is not found, use `python` instead of `py -3.12`.

## Optional
- Run the tests: `.venv\Scripts\python.exe -m tests.test_core`
- Regenerate the Responsible AI evaluation (about 10 minutes): `.venv\Scripts\python.exe -W ignore -m evaluation.run_evaluation`

## macOS / Linux
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run streamlit_app.py
```
On macOS, allow camera access for Terminal in *System Settings > Privacy & Security > Camera*.

## Troubleshooting
| Problem | Fix |
|---|---|
| `py` / `python` not recognised | Reinstall Python and tick "Add python.exe to PATH". |
| `pip install` fails | Check the internet connection or proxy; run `setup.bat` again. |
| "Could not open camera" | Close Teams/Zoom/Camera app; check the Windows camera privacy setting; try *Advanced > Camera index = 1*. |
| Browser doesn't open | Open <http://localhost:8501> manually. |
| Port 8501 in use | `.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.port 8502` |
| `CascadeClassifier` error | You are not using the project's `.venv`; run through `run_app.bat`. |
