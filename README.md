# Railway Accident Analyzer

**Fully offline, reproducible pipeline for sensitive Indian Railways accident data (2005‑2025).**  
Cleans 7,000+ rows of Excel, resolves station names with a local LLM, extracts text/tables from hand‑scanned PDFs using Vision Transformers, and generates safety analyses – all inside an air‑gapped environment.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

---

## Table of Contents
- [Why This Exists](#why-this-exists)
- [Architecture (End Goal)](#architecture-end-goal)
- [Current Status](#current-status)
- [Getting Started (Local Development)](#getting-started-local-development)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Usage](#usage)
  - [Run the Full ETL Pipeline](#run-the-full-etl-pipeline)
  - [Run a Jupyter Notebook](#run-a-jupyter-notebook)
- [Checkpoints & Resumability](#checkpoints--resumability)
- [Testing](#testing)
- [Future Phases (Docker, OCR, LLM)](#future-phases-docker-ocr-llm)
- [Contributing](#contributing)
- [License](#license)

---

## Why This Exists
Indian Railways holds decades of accident reports in Excel and scanned PDFs. This project:
- **Ingests & cleans** messy, multi‑sheet Excel data (2011‑2025).
- **Standardises** cryptic department names and accident types.
- **Prepares** data for downstream OCR and LLM analysis – all while respecting the strict **air‑gap requirement** (no cloud APIs, no internet).

---

## Architecture (End Goal)

```
┌─────────────────┐      ┌─────────────────┐      ┌─────────────────┐
│   Ollama         │      │   OCR Engine     │      │ Pipeline Manager │
│  (Qwen 2.5)      │◄────►│ (Surya/Docling)  │◄────►│ (ETL/LLM orchestr.)│
│  http:11434      │      │  PDF→TXT         │      │ Typer CLI        │
└─────────────────┘      └─────────────────┘      └─────────────────┘
         ▲                        ▲                        ▲
         └────────── Shared Volumes (data/, configs/) ─────┘
                Docker Compose (fully air‑gapped)
```

The final product runs with a single `docker compose up` – zero external calls.

---

## Current Status
- ✅ **Phase 1: Excel ETL pipeline** – fully functional in local Python.
- ✅ Robust configuration loading from YAML files.
- ✅ Checkpointing: processed data saved as `.pkl` to avoid re‑runs.
- 🔜 **Next:** add Typer CLI, then containerise the OCR engine.

---

## Getting Started (Local Development)

### Prerequisites
- Python 3.10 or 3.11
- [**`uv`**](https://github.com/astral-sh/uv) – a very fast Python package manager. Install it with:
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
  (or see the [official docs](https://docs.astral.sh/uv/) for Windows/macOS)
- Git

### 1. Clone the repository
```bash
git clone https://github.com/your-username/railway-accident-analyzer.git
cd railway-accident-analyzer
```

### 2. Create a virtual environment and install dependencies with `uv`
```bash
uv venv
source .venv/bin/activate   # Linux/macOS
.venv\Scripts\activate      # Windows
uv pip install -r requirements.txt
```

### 3. Add your data
Place the Excel file (`2006-2026.xlsx`) inside `data/test/raw/excel/`.  
(PDFs will go in `data/test/raw/pdf/` later.)

### 4. Review configuration
Check `configs/config.yaml` – the default `active_mode: "test"` points to the sample data folder. You can switch to `prod` when you have the full dataset.

---

## Project Structure
```
railway-accident-analyzer/
├── configs/
│   ├── config.yaml          # Master settings (active mode, paths)
│   └── mappings.yaml        # String mappings for departments/accident types
├── data/
│   ├── test/                # Small sample data for development
│   │   ├── raw/
│   │   │   └── excel/       # <-- Put your sample Excel here
│   │   ├── processed/       # ETL checkpoints appear here
│   │   └── reference/       # Golden files for tests
│   └── prod/                # Full dataset (user‑provided)
│       ├── raw/
│       ├── processed/
│       └── reference/
├── src/
│   ├── __init__.py
│   ├── etl/
│   │   ├── __init__.py
│   │   └── excel_pipeline.py   # Core ETL functions
│   └── utils/
│       ├── __init__.py
│       └── config_loader.py    # Loads & validates YAML configs
├── notebooks/
│   └── 01_Excel_Data_EDA.ipynb # Interactive EDA
├── tests/                       # (future) pytest suite
├── docker/                      # (future) Dockerfiles for OCR/manager
├── main.py                      # (future) Typer CLI entry point
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Configuration
All runtime settings live in `configs/`. You never need to touch Python code to change paths, prompts, or model parameters.

| File              | Purpose                                |
|-------------------|----------------------------------------|
| `config.yaml`     | Active mode (`test`/`prod`), data paths, Excel processing options |
| `mappings.yaml`   | Spelling corrections for departments and accident types |

To switch to the full dataset, change `active_mode` to `"prod"` and ensure your data is in `data/prod/raw/excel/`.

---

## Usage

### Run the Full ETL Pipeline
From the project root (with the virtual environment active):
```bash
python -c "
from src.utils.config_loader import AppConfig
from src.etl.excel_pipeline import run_full_etl
config = AppConfig()
df = run_full_etl(config)
print(df.head())
"
```
This will:
1. Load and filter the Excel sheets.
2. Impute missing departments.
3. Standardise categories.
4. Add time‑based features (year, month, season, etc.).
5. Save a checkpoint to `data/test/processed/step1_cleaned_excel.pkl`.

If you re‑run the same command, it will **skip** processing because the checkpoint already exists.

### Run a Jupyter Notebook
```bash
jupyter notebook notebooks/01_Excel_Data_EDA.ipynb
```
The notebook already contains the same ETL logic and lets you explore the cleaned data interactively.

---

## Checkpoints & Resumability
Every major step writes its output to `data/<mode>/processed/`. The pipeline detects existing files and avoids redundant work. This is critical when later steps (like OCR on 120 PDFs) take hours – you never want to rerun them accidentally.

---

## Testing
*(To be implemented in Phase 2)*  
We use **pytest** with Golden Files:
- For deterministic tasks (temperature=0 LLM calls), a reference output is stored in `tests/golden_data/`.
- Any intentional prompt change will cause a test failure, alerting you to review the impact.

---

## Future Phases (Docker, OCR, LLM)
1. **Phase 2** – Add a Typer CLI (`main.py etl`, `main.py ocr`, `main.py llm`).
2. **Phase 3** – Containerise the OCR engine (Surya/Docling) with its own GPU‑enabled Dockerfile.
3. **Phase 4** – Integrate Ollama for station‑name resolution and safety analysis.
4. **Phase 5** – Orchestrate everything via `docker-compose.yml` – the one‑command air‑gapped setup.

---

## Contributing
This project is part of a final‑year B.Tech thesis and internship work for Indian Railways. Contributions, suggestions, and bug reports are welcome. Please open an issue or a pull request.

---

## License
Distributed under the MIT License. See `LICENSE` for more information.