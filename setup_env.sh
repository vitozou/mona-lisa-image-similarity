#!/bin/bash
set -e

# Create venv if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate venv
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install dependencies
echo "Installing dependencies..."
# Combine requirements to avoid conflicts/redundancy
# Using a temporary file to merge
cat embeddings/requirements.txt similarity_search/requirements.txt | sort | uniq > temp_requirements.txt
pip install -r temp_requirements.txt
rm temp_requirements.txt

echo "Environment setup complete."
