"""
Main entry point for the Emotion-Aware NLP Dashboard
Clean, minimal MVP implementation
"""

import sys
from pathlib import Path

# Add the project root to the Python path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# Import and run the basic dashboard
from app.ui.dashboard_basic import main

if __name__ == "__main__":
    main()