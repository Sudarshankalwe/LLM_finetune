# LLM Fine-tuning POC (Qwen2 1.5B)

## Setup
1. Create a Python virtual environment:
   - Windows:
     - `python -m venv venv`
   - macOS / Linux:
     - `python3 -m venv venv`

2. Activate the environment:
   - Windows PowerShell:
     - `venv\Scripts\Activate.ps1`
   - Windows Command Prompt:
     - `venv\Scripts\activate.bat`
   - macOS / Linux:
     - `source venv/bin/activate`

3. Install dependencies:
   - `pip install -r requirements.txt`

## Usage
1. Add your dataset files to `data/raw/`.
   - Supported formats: `.csv`, `.xlsx`, `.xls`, `.pdf`, `.json`, `.docx`

2. Prepare and train:
   - `python src/train.py`

## Output
- Fine-tuned model in `models/qwen-finetuned/`
- Training data is generated in `data/processed/train.json`

## Notes
- `src/train.py` now prepares raw data automatically by converting `data/raw/*` into JSON and building `data/processed/train.json` before training.
- If you want to only prepare data, run:
  - `python src/data_preparation.py`
- Use `src/interence.py` to run inference with the fine-tuned model after training.
- If you have `.docx` source files, they are now supported by the data preparation script.