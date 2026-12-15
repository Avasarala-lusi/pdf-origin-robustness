#!/bin/sh
# Download the three image folders from the ForensicsDetective dataset into data/.
set -e
cd "$(dirname "$0")"
git clone --filter=blob:none --no-checkout https://github.com/luquar3/ForensicsDetective.git data
cd data
git sparse-checkout set --no-cone '/word_pdfs_png/' '/google_docs_pdfs_png/' '/python_pdfs_png/'
git checkout --quiet b8e6836  # Justin Del Vecchio's original version of the dataset
