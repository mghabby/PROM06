"""
Main Streamlit application entry point
"""

import sys
from pathlib import Path

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from app.ui.dashboard import main

if __name__ == "__main__":
    main()
