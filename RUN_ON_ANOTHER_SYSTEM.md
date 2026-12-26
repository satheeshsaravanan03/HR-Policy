# Run the HR Policy app on another computer

This guide starts from a fresh checkout. It does not include or display any `.env` values. Keep your existing `.env` file private and copy it into the project root on the new computer.

## What you need

- Git
- Python 3.13 (the version used by this project's current setup instructions)
- Internet access for installing Python packages and downloading the local embedding model on first index build
- The repository files, including the `corpus/` policy documents
- A project-root `.env` file with `GROQ_API_KEY` for generated answers

The app uses local embeddings and local Chroma storage by default. Retrieve/search modes can work without a Groq key; Ask mode needs a valid `GROQ_API_KEY` to generate an answer. Do not paste `.env` contents into chat, logs, screenshots, or Git.

## Windows PowerShell setup

Open PowerShell in the folder where you want the project, then run:

```powershell
git clone https://github.com/satheeshsaravanan03/HR-Policy.git
Set-Location HR-Policy
py -3.13 --version
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Copy the already prepared `.env` into this `HR-Policy` folder. Do not overwrite it if it is already there. Check that it exists without printing its contents:

```powershell
Test-Path .env
```

Build the local search index. This may take a while the first time because FastEmbed downloads its model:

```powershell
.\.venv\Scripts\python.exe scripts\01_ingest.py
```

Start the app:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address Streamlit prints, normally `http://localhost:8501`.

## macOS or Linux setup

```bash
git clone https://github.com/satheeshsaravanan03/HR-Policy.git
cd HR-Policy
python3.13 --version
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

Copy the existing `.env` into the `HR-Policy` folder without printing its contents. Confirm only that it exists:

```bash
test -f .env && echo ".env exists"
```

Then build the index and launch the app:

```bash
.venv/bin/python scripts/01_ingest.py
.venv/bin/python -m streamlit run app.py
```

Open the local address Streamlit prints, normally `http://localhost:8501`.

## First-use check

1. Choose **Retrieve** and search for `Acme annual leave days`. This checks local indexing and retrieval without making a generation API call.
2. Choose **Ask** and ask `How many annual leave days does an Acme full-time employee receive per calendar year?` Check that the answer cites retrieved Acme policy evidence. This step needs a valid Groq key.
3. Ask about an unsupported topic, such as SoftSuave sabbatical entitlement. Check that the app declines to invent a policy rule.

## Optional test run

Run the focused existing tests after dependencies are installed:

```powershell
.\.venv\Scripts\python.exe -m unittest scripts.test_week11_tracing scripts.test_agent scripts.test_workflows scripts.test_employee_data scripts.test_week10_a2a scripts.test_week10_crewai -v
```

On macOS/Linux, replace the Python executable at the start with `.venv/bin/python`.

## If a step fails

- **Python version not found:** install Python 3.13, reopen the terminal, and retry the version check. Do not silently use a different interpreter for the virtual environment.
- **Package install fails:** keep the full error, confirm internet access, and rerun the exact `pip install -r requirements.txt` command with the virtual-environment Python. Do not randomly upgrade or downgrade individual packages.
- **Missing policy corpus file:** confirm the checkout contains `corpus/` and that the listed policy files are present. Restore missing tracked files before ingest.
- **Ingest fails downloading the embedding model:** confirm internet access and free disk space, then rerun the ingest command. The model is cached after a successful download.
- **Ask reports a missing/invalid provider key:** confirm `GROQ_API_KEY` is set in the project-root `.env`; do not print the key. Restart Streamlit after changing `.env`. Retrieve should still be available without it.
- **A Groq rate limit or service error appears:** use Retrieve to inspect evidence, wait and retry Ask, and report the provider error separately from retrieval results.
- **Port 8501 is occupied:** stop the other Streamlit process or start with `--server.port 8502`, then open the address Streamlit prints.
- **App cannot find the index:** run `scripts/01_ingest.py` from the repository root, then restart Streamlit.

## Copy this instruction to Codex on the new computer

> Follow `RUN_ON_ANOTHER_SYSTEM.md` from the repository root. First inspect the files and current Git changes. Keep `.env` values private: never display, copy into output, or commit them. Use the documented Python 3.13 virtual environment and install from `requirements.txt`. Check that `.env` and the corpus exist without printing secrets, build the index, run the optional focused tests, then launch Streamlit and verify the first-use checks. Run commands one at a time and stop at the first failure. Read the full error, make the smallest relevant correction, and retry that step. Do not change dependency versions, delete project data, or claim a check passed unless you ran it. At the end, report the exact commands and results, the local URL, and any remaining blocker.

## Limits

These steps make setup repeatable, but no guide can guarantee success on every computer. OS architecture, network access, available disk space, Python installation, and provider availability can still cause failures. Keep the full error output (with secrets removed) when asking for help.
