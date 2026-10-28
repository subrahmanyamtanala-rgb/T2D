#!/usr/bin/env bash
# Collect every file for the Editorial Manager upload into submission/CMPB_submission_bundle.zip.
set -euo pipefail
cd "$(dirname "$0")"
B=$(mktemp -d)/CMPB_submission
mkdir -p "$B/figures"
cp cover_letter.pdf "$B/01_cover_letter.pdf"
cp highlights.pdf "$B/02_highlights.pdf"
sed -n 's/^ *\\item \(.*\)$/\1/p' highlights.tex | sed 's/\\%/%/g' > "$B/02_highlights.txt"
cp manuscript.pdf "$B/03_manuscript.pdf"
cp submission/cmpb_latex_source.zip "$B/04_manuscript_latex_source.zip"
cp submission/fig*.pdf "$B/figures/"
cp supplementary.pdf "$B/05_supplementary_material.pdf"
cp declaration_of_interest.pdf "$B/06_declaration_of_interest.pdf"
cp ethics_statement.pdf "$B/07_ethics_statement.pdf"
cp abstract_plain.txt "$B/abstract.txt"
cat > "$B/UPLOAD_GUIDE.txt" <<'TXT'
Computer Methods and Programs in Biomedicine - Editorial Manager upload
(item types as named in Editorial Manager; choose the closest match offered)

Cover Letter                     01_cover_letter.pdf
Highlights                       02_highlights.txt (editable) or 02_highlights.pdf
Manuscript                       04_manuscript_latex_source.zip  (LaTeX source: .tex, .bib, .bbl, figures)
                                 03_manuscript.pdf               (if a PDF of the manuscript is also requested)
Figure                           figures/fig1_pipeline.pdf ... fig7_shap.pdf (one item per figure)
Supplementary Material           05_supplementary_material.pdf
Declaration of Interest          06_declaration_of_interest.pdf
Ethics statement / other         07_ethics_statement.pdf
Abstract (paste into the form)   abstract.txt

Before submitting: confirm name and affiliation, edit the generative-AI
declaration to describe your actual use, and make the GitHub repository
public (or add a Zenodo DOI) so the data and code statement is accurate.
TXT
rm -f submission/CMPB_submission_bundle.zip
(cd "$(dirname "$B")" && zip -qr - CMPB_submission) > submission/CMPB_submission_bundle.zip
rm -rf "$(dirname "$B")"
echo "bundle: submission/CMPB_submission_bundle.zip"
