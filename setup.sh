#!/bin/bash

echo "Checking for Conda..."
if ! command -v conda &> /dev/null; then
    echo "Conda is not installed or not in PATH."
    echo "Install Miniconda/Anaconda and add to your PATH."
    exit 1
fi

echo "Conda found"
echo "Creating Conda environment"

conda env create -f environment.yml
if [ $? -ne 0 ]; then
    echo "ERROR: Failed to create environment"
    exit 1
fi

echo "Activating NLP environment..."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate psych_nlp

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to activate environment 'psych_nlp'."
    echo "Run setup.sh first to create the environment."
    exit 1
fi

# fixing a srsly package issue
pip uninstall srsly -y > /dev/null 2>&1
pip install srsly --no-cache-dir

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to fix srsly package."
    exit 1
fi

echo "Downloading ScispaCy model..."
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_md-0.5.4.tar.gz

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to download the ScispaCy model, check the error code."
    exit 1
fi

echo "Setup complete, use run.sh to start the application"