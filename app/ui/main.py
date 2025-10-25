"""
Main Streamlit application entry point - Optimized version with proper termination
"""

import sys
from pathlib import Path

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from app.ui.dashboard_optimized import main

if __name__ == "__main__":
    main()