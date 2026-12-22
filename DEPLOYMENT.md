# Free Deployment Guide for Q-TRACE

Q-TRACE works **100% locally and on free cloud hosting tiers** with zero paid APIs. Below are the three best completely free ways to host it publicly.

---

## Option 1: Streamlit Community Cloud (Fastest — ~3 Minutes, Free Forever, No Card)

Best for sharing the interactive **11-page Streamlit Research Laboratory** (`app.py`).

### Step 1 — Push this project to GitHub
Create a new empty repository on GitHub (e.g., `q-trace`), then run inside this project folder:

```bash
git init
git add .
git commit -m "Deploy Q-TRACE research platform"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
git push -u origin main
```

### Step 2 — Deploy on Streamlit Cloud
1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app** -> **Yup, I have an app**.
3. Select your repository, branch `main`, and main file path: `app.py`.
4. Open **Advanced settings** and select **Python 3.10** (or **3.11**).
5. Click **Deploy!**.

> **Persistence tip:** Streamlit Community Cloud uses an ephemeral local filesystem (SQLite resets when the container sleeps). To persist experiments permanently for free, create a free PostgreSQL database on **Neon** (https://neon.tech) or **Supabase**, install `psycopg2-binary` (add `psycopg2-binary==2.9.10` to `requirements.txt` for Linux), and add this in Streamlit Cloud **App settings -> Secrets / Environment**:
> ```toml
> QTRACE_DATABASE_URL = "postgresql+psycopg2://USER:PASSWORD@HOST/DBNAME?sslmode=require"
> ```

---

## Option 2: Hugging Face Spaces (Best Free Specs — 2 vCPU, 16 GB RAM, No Card)

Best if you want **high memory (16 GB RAM)** for larger density-matrix / statevector sweeps **plus** live Linux **Qiskit + Qiskit Aer** (`OptionalQiskitBackend`) inside Docker.

1. Create a free account at https://huggingface.co.
2. Click **New Space** -> name it `q-trace` -> choose **Docker** (Blank) -> **Free (CPU basic · 2 vCPU · 16 GB)**.
3. Add Space metadata at the top of your `README.md` on Hugging Face (or in the Space `README.md`):
   ```yaml
   ---
   title: Q-TRACE Quantum Reliability Lab
   sdk: docker
   app_port: 8501
   ---
   ```
4. Push the repository to the Space remote:
   ```bash
   git remote add hf https://huggingface.co/spaces/<YOUR_HF_USER>/q-trace
   git push hf main
   ```
5. Hugging Face builds `Dockerfile` automatically (including `qiskit`, `qiskit-aer`, `cirq-core`, `pennylane`, and `mitiq`) and serves Q-TRACE live on HTTPS.

---

## Option 3: Free Docker Web Service (Render / Koyeb) for UI or REST API

Because `Dockerfile` honors `${PORT:-8501}`, the exact same image runs on Render or Koyeb:

- **UI Service**: Leave the default container command (`app.py`).
- **REST API Service**: Set the start command to:
  ```bash
  python -m api.server
  ```
  (or via Gunicorn if added: `gunicorn -b 0.0.0.0:$PORT "api.server:create_app()"`).
- **Recommended memory note**: Render's free Web Service has 512 MB RAM, which can be tight when Cirq + PennyLane + SciPy are loaded together. For the full heavy quantum stack on a free tier, **Hugging Face Spaces (16 GB RAM)** or **Streamlit Community Cloud (~1 GB+)** is strongly recommended.
