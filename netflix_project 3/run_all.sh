#!/usr/bin/env bash
# Rebuilds the notebook, executes it (regenerating figures + metrics) and exports an HTML copy.
set -e
cd "$(dirname "$0")/src" && python3 build_notebook.py
cd ../notebooks
jupyter nbconvert --to notebook --execute --inplace netflix_content_evolution.ipynb --ExecutePreprocessor.timeout=300
jupyter nbconvert --to html netflix_content_evolution.ipynb --output ../outputs/netflix_content_evolution.html
echo "Done. See outputs/ and REPORT.md"
