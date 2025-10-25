"""
Health check endpoint for Docker and Fly.io deployment
"""

import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import psutil
import streamlit as st

# Add the project root to the Python path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from config.settings import get_config

logger = logging.getLogger(__name__)


def get_system_health() -> Dict[str, Any]:
    """
    Get system health information
    
    Returns:
        Dictionary with health status and metrics
    """
    try:
        # Get system metrics
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage('/')
        
        # Get application config
        config = get_config()
        
        health_status = {
            "status": "healthy",
            "timestamp": datetime.utcnow().isoformat(),
            "version": "1.0.0",
            "uptime": time.time(),
            "system": {
                "cpu_percent": cpu_percent,
                "memory": {
                    "total": memory.total,
                    "available": memory.available,
                    "percent": memory.percent,
                    "used": memory.used
                },
                "disk": {
                    "total": disk.total,
                    "free": disk.free,
                    "used": disk.used,
                    "percent": (disk.used / disk.total) * 100
                }
            },
            "application": {
                "config_loaded": config is not None,
                "models_configured": "model" in config if config else False,
                "twitter_api_configured": "twitter_api" in config if config else False,
                "gdpr_compliance": config.get("ethics", {}).get("gdpr_compliance", False) if config else False
            },
            "checks": {
                "config_validation": _check_config(),
                "dependencies": _check_dependencies(),
                "disk_space": disk.free > 100 * 1024 * 1024,  # 100MB free
                "memory_usage": memory.percent < 90,  # Less than 90% memory usage
                "cpu_usage": cpu_percent < 80  # Less than 80% CPU usage
            }
        }
        
        # Determine overall health
        all_checks_passed = all(health_status["checks"].values())
        if not all_checks_passed:
            health_status["status"] = "unhealthy"
        
        return health_status
        
    except Exception as e:
        logger.error(f"Error getting system health: {e}")
        return {
            "status": "error",
            "timestamp": datetime.utcnow().isoformat(),
            "error": str(e)
        }


def _check_config() -> bool:
    """Check if configuration is valid"""
    try:
        config = get_config()
        return config is not None and isinstance(config, dict)
    except Exception:
        return False


def _check_dependencies() -> bool:
    """Check if critical dependencies are available"""
    try:
        import torch
        import transformers
        import streamlit
        import pandas
        import numpy
        import plotly
        return True
    except ImportError:
        return False


def create_health_check_page():
    """Create Streamlit health check page"""
    st.set_page_config(
        page_title="Health Check",
        page_icon="🏥",
        layout="wide"
    )
    
    st.title("🏥 System Health Check")
    st.markdown("---")
    
    # Get health status
    health = get_system_health()
    
    # Display overall status
    if health["status"] == "healthy":
        st.success("✅ System is healthy")
    elif health["status"] == "unhealthy":
        st.error("❌ System is unhealthy")
    else:
        st.error("💥 System error")
    
    # Display health information
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 System Metrics")
        if "system" in health:
            sys_info = health["system"]
            
            # CPU Usage
            cpu_percent = sys_info["cpu_percent"]
            st.metric("CPU Usage", f"{cpu_percent:.1f}%")
            
            # Memory Usage
            memory = sys_info["memory"]
            st.metric("Memory Usage", f"{memory['percent']:.1f}%")
            
            # Disk Usage
            disk = sys_info["disk"]
            st.metric("Disk Usage", f"{disk['percent']:.1f}%")
    
    with col2:
        st.subheader("🔧 Application Status")
        if "application" in health:
            app_info = health["application"]
            
            for key, value in app_info.items():
                status = "✅" if value else "❌"
                st.write(f"{status} {key.replace('_', ' ').title()}")
    
    # Display health checks
    st.subheader("🔍 Health Checks")
    if "checks" in health:
        checks = health["checks"]
        
        for check_name, passed in checks.items():
            status = "✅" if passed else "❌"
            st.write(f"{status} {check_name.replace('_', ' ').title()}")
    
    # Display raw JSON
    with st.expander("📋 Raw Health Data"):
        st.json(health)
    
    # Auto-refresh
    if st.button("🔄 Refresh"):
        st.rerun()


if __name__ == "__main__":
    create_health_check_page()
