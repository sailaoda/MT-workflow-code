#!/bin/bash

echo "Setting up Multi-Workflow environment..."

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    python -m venv venv
    echo "Created virtual environment"
fi

# Activate virtual environment
source venv/bin/activate

# Install requirements
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
    echo "Installed Python dependencies"
else
    echo "requirements.txt not found, please install dependencies manually"
fi

# Set up additional dependencies
mkdir -p logs
mkdir -p output
mkdir -p eval_results

echo "Environment setup completed!"
echo "To activate the environment, run: source venv/bin/activate" 