#!/usr/bin/env python3
"""
Entry point for running the enhanced Streamlit dashboard with GoEmotions emotion classification
"""
import subprocess
import sys
from pathlib import Path

def main():
    """Run the enhanced Streamlit dashboard with GoEmotions emotion classification"""
    # Get the path to the dashboard
    dashboard_path = Path(__file__).parent / "app" / "ui" / "dashboard_v6.py"
    
    if not dashboard_path.exists():
        print(f"❌ Dashboard file not found: {dashboard_path}")
        sys.exit(1)
    
    # Run Streamlit
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(dashboard_path),
            "--server.port", "8501",
            "--server.address", "0.0.0.0"
        ], check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ Error running dashboard: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n👋 Dashboard stopped by user")
        sys.exit(0)

if __name__ == "__main__":
    main()
