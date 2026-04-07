#!/bin/bash
# Setup script for Smart Resume Analyzer
# Run this once to set up everything

echo "Creating virtual environment..."
python3 -m venv venv

echo "Activating virtual environment..."
source venv/bin/activate

echo "Installing dependencies..."
pip install -r requirements.txt

echo "Downloading NLTK data..."
python -c "
import nltk
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
print('NLTK data downloaded!')
"

echo ""
echo "Setup complete! To run the app:"
echo "  source venv/bin/activate"
echo "  streamlit run app.py"
