"""
Main entry point for the Emotion-Aware NLP Dashboard
Clean Streamlit implementation
"""

import sys
from pathlib import Path

# Add the project root to the Python path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# Import and run the main function
from app.ui.app import main

if __name__ == "__main__":
    main()