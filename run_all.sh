#!/usr/bin/env bash
# Run the laptop/CPU stages from the project root.
set -euo pipefail

# The processed dataset is included. Only rebuild it when it is absent.
if [ ! -f data/processed/daraz_reviews.csv ]; then
  echo "Processed dataset not found. Add the two source CSVs expected by src/prep_data.py first."
  python src/prep_data.py
else
  echo "Using included processed dataset. Skipping raw-data preparation."
fi

python -m spacy download en_core_web_sm
python src/baseline.py
python src/run_full_extraction.py

# Keep manually completed annotation sheets; create new sheets only if missing.
if [ ! -f results/aspect_sample_to_label.csv ] || [ ! -f results/ner_sample_to_label.csv ]; then
  python src/annotation.py make
else
  echo "Existing annotation sheets preserved. Run 'python src/annotation.py score' to reproduce scores."
fi
