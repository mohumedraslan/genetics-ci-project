#!/usr/bin/env bash
set -e
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/run_experiments.py
python src/generate_report.py
echo "Report generated at results/report.docx"
