#!/bin/bash

if ! command -v conda &> /dev/null; then
    echo "Conda is not installed or not in PATH."
    echo "Install Miniconda/Anaconda and add to your PATH."
    exit 1
fi

echo "Activating nlp environment..."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate psych_nlp

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to activate environment 'psych_nlp'."
    echo "Run setup.sh first to create the environment."
    exit 1
fi

echo "Starting application"
streamlit run src/app.py