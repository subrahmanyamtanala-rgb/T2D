#!/usr/bin/env bash
# Build all submission files: figures, manuscript, highlights and cover letter.
set -euo pipefail
cd "$(dirname "$0")"
python make_assets.py --results ../results/revision --external ../results/external_nhanes --robustness ../results/robustness --out .
(cd figures && pdflatex -interaction=nonstopmode -halt-on-error fig1_pipeline.tex >/dev/null && rm -f fig1_pipeline.aux fig1_pipeline.log)
for doc in manuscript supplementary highlights cover_letter declaration_of_interest ethics_statement response_to_review; do
  latexmk -pdf -interaction=nonstopmode -halt-on-error "$doc.tex" >/dev/null
done
latexmk -c >/dev/null; rm -f submission/*_latex_source.zip
python make_submission.py
bash make_bundle.sh
echo "Built: manuscript.pdf supplementary.pdf highlights.pdf cover_letter.pdf"
