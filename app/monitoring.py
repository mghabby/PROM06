"""
Monitoring and logging system for Emotion-Aware NLP Dashboard
"""

import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil
import streamlit as st

# Add the project root to the Python path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from config.settings import get_config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


class MonitoringSystem:
    """Comprehensive monitoring system for the dashboard"""
    
    def __init__(self):
        """Initialize monitoring system"""
        self.config = get_config()
        self.metrics = {}
        self.alerts = []
        self.start_time = time.time()
        
    def get_system_metrics(self) -> Dict[str, Any]:
        """Get comprehensive system metrics"""
        try:
            # CPU metrics
            cpu_percent = psutil.cpu_percent(interval=1)
            cpu_count = psutil.cpu_count()
            cpu_freq = psutil.cpu_freq()
            
            # Memory metrics
            memory = psutil.virtual_memory()
            swap = psutil.swap_memory()
            
            # Disk metrics
            disk = psutil.disk_usage('/')
            disk_io = psutil.disk_io_counters()
            
            # Network metrics
            network_io = psutil.net_io_counters()
            
            # Process metrics
            process = psutil.Process()
            process_memory = process.memory_info()
            process_cpu = process.cpu_percent()
            
            metrics = {
                'timestamp': datetime.utcnow().isoformat(),
                'uptime': time.time() - self.start_time,
                'system': {
                    'cpu': {
                        'percent': cpu_percent,
                        'count': cpu_count,
                        'frequency': {
                            'current': cpu_freq.current if cpu_freq else None,
                            'min': cpu_freq.min if cpu_freq else None,
                            'max': cpu_freq.max if cpu_freq else None
                        }
                    },
                    'memory': {
                        'total': memory.total,
                        'available': memory.available,
                        'used': memory.used,
                        'free': memory.free,
                        'percent': memory.percent,
                        'cached': memory.cached,
                        'buffers': memory.buffers
                    },
                    'swap': {
                        'total': swap.total,
                        'used': swap.used,
                        'free': swap.free,
                        'percent': swap.percent
                    },
                    'disk': {
                        'total': disk.total,
                        'used': disk.used,
                        'free': disk.free,
                        'percent': (disk.used / disk.total) * 100,
                        'read_bytes': disk_io.read_bytes if disk_io else 0,
                        'write_bytes': disk_io.write_bytes if disk_io else 0
                    },
                    'network': {
                        'bytes_sent': network_io.bytes_sent,
                        'bytes_recv': network_io.bytes_recv,
                        'packets_sent': network_io.packets_sent,
                        'packets_recv': network_io.packets_recv
                    }
                },
                'application': {
                    'process': {
                        'pid': process.pid,
                        'memory': {
                            'rss': process_memory.rss,
                            'vms': process_memory.vms
                        },
                        'cpu_percent': process_cpu,
                        'num_threads': process.num_threads(),
                        'create_time': process.create_time()
                    }
                }
            }
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error getting system metrics: {e}")
            return {'error': str(e)}
    
    def get_application_metrics(self) -> Dict[str, Any]:
        """Get application-specific metrics"""
        try:
            # Get session state metrics
            session_metrics = {
                'total_sessions': len(st.session_state) if hasattr(st, 'session_state') else 0,
                'active_sessions': 1,  # Current session
                'session_data_size': sys.getsizeof(st.session_state) if hasattr(st, 'session_state') else 0
            }
            
            # Get configuration metrics
            config_metrics = {
                'config_loaded': self.config is not None,
                'models_configured': 'model' in self.config if self.config else False,
                'twitter_api_configured': 'twitter_api' in self.config if self.config else False,
                'gdpr_compliance': self.config.get('ethics', {}).get('gdpr_compliance', False) if self.config else False
            }
            
            # Get feature usage metrics
            feature_metrics = {
                'sentiment_analysis_requests': self.metrics.get('sentiment_requests', 0),
                'emotion_classification_requests': self.metrics.get('emotion_requests', 0),
                'lime_explanations_generated': self.metrics.get('lime_explanations', 0),
                'shap_explanations_generated': self.metrics.get('shap_explanations', 0),
                'tweets_processed': self.metrics.get('tweets_processed', 0),
                'api_calls_made': self.metrics.get('api_calls', 0)
            }
            
            # Get performance metrics
            performance_metrics = {
                'avg_sentiment_inference_time': self.metrics.get('avg_sentiment_time', 0),
                'avg_emotion_inference_time': self.metrics.get('avg_emotion_time', 0),
                'avg_lime_explanation_time': self.metrics.get('avg_lime_time', 0),
                'avg_shap_explanation_time': self.metrics.get('avg_shap_time', 0),
                'error_rate': self.metrics.get('error_rate', 0),
                'success_rate': self.metrics.get('success_rate', 100)
            }
            
            return {
                'timestamp': datetime.utcnow().isoformat(),
                'session': session_metrics,
                'configuration': config_metrics,
                'features': feature_metrics,
                'performance': performance_metrics
            }
            
        except Exception as e:
            logger.error(f"Error getting application metrics: {e}")
            return {'error': str(e)}
    
    def record_metric(self, metric_name: str, value: Any) -> None:
        """Record a custom metric"""
        try:
            self.metrics[metric_name] = value
            logger.info(f"Metric recorded: {metric_name} = {value}")
        except Exception as e:
            logger.error(f"Error recording metric {metric_name}: {e}")
    
    def increment_counter(self, counter_name: str, increment: int = 1) -> None:
        """Increment a counter metric"""
        try:
            current_value = self.metrics.get(counter_name, 0)
            self.metrics[counter_name] = current_value + increment
            logger.debug(f"Counter incremented: {counter_name} = {self.metrics[counter_name]}")
        except Exception as e:
            logger.error(f"Error incrementing counter {counter_name}: {e}")
    
    def record_timing(self, timing_name: str, duration: float) -> None:
        """Record a timing metric"""
        try:
            # Update average timing
            current_avg = self.metrics.get(f'avg_{timing_name}', 0)
            current_count = self.metrics.get(f'{timing_name}_count', 0)
            
            new_count = current_count + 1
            new_avg = ((current_avg * current_count) + duration) / new_count
            
            self.metrics[f'avg_{timing_name}'] = new_avg
            self.metrics[f'{timing_name}_count'] = new_count
            
            logger.debug(f"Timing recorded: {timing_name} = {duration:.3f}s (avg: {new_avg:.3f}s)")
        except Exception as e:
            logger.error(f"Error recording timing {timing_name}: {e}")
    
    def check_alerts(self) -> List[Dict[str, Any]]:
        """Check for alert conditions"""
        alerts = []
        
        try:
            system_metrics = self.get_system_metrics()
            
            if 'system' in system_metrics:
                # CPU alert
                if system_metrics['system']['cpu']['percent'] > 80:
                    alerts.append({
                        'type': 'cpu_high',
                        'severity': 'warning',
                        'message': f"High CPU usage: {system_metrics['system']['cpu']['percent']:.1f}%",
                        'timestamp': datetime.utcnow().isoformat()
                    })
                
                # Memory alert
                if system_metrics['system']['memory']['percent'] > 90:
                    alerts.append({
                        'type': 'memory_high',
                        'severity': 'critical',
                        'message': f"High memory usage: {system_metrics['system']['memory']['percent']:.1f}%",
                        'timestamp': datetime.utcnow().isoformat()
                    })
                
                # Disk alert
                if system_metrics['system']['disk']['percent'] > 85:
                    alerts.append({
                        'type': 'disk_high',
                        'severity': 'warning',
                        'message': f"High disk usage: {system_metrics['system']['disk']['percent']:.1f}%",
                        'timestamp': datetime.utcnow().isoformat()
                    })
            
            # Application alerts
            if self.metrics.get('error_rate', 0) > 10:
                alerts.append({
                    'type': 'error_rate_high',
                    'severity': 'warning',
                    'message': f"High error rate: {self.metrics['error_rate']:.1f}%",
                    'timestamp': datetime.utcnow().isoformat()
                })
            
            if self.metrics.get('avg_sentiment_time', 0) > 0.5:
                alerts.append({
                    'type': 'performance_slow',
                    'severity': 'warning',
                    'message': f"Slow sentiment analysis: {self.metrics['avg_sentiment_time']:.3f}s",
                    'timestamp': datetime.utcnow().isoformat()
                })
            
            self.alerts.extend(alerts)
            
        except Exception as e:
            logger.error(f"Error checking alerts: {e}")
        
        return alerts
    
    def get_logs(self, level: str = 'INFO', limit: int = 100) -> List[Dict[str, Any]]:
        """Get application logs"""
        try:
            logs = []
            log_file = Path('app.log')
            
            if log_file.exists():
                with open(log_file, 'r') as f:
                    lines = f.readlines()
                    
                # Filter by level and limit
                filtered_lines = []
                for line in lines[-limit:]:
                    if level.upper() in line.upper():
                        filtered_lines.append(line)
                
                # Parse log lines
                for line in filtered_lines:
                    try:
                        # Simple log parsing (adjust based on your log format)
                        parts = line.strip().split(' - ', 3)
                        if len(parts) >= 4:
                            logs.append({
                                'timestamp': parts[0],
                                'logger': parts[1],
                                'level': parts[2],
                                'message': parts[3]
                            })
                    except Exception:
                        logs.append({
                            'timestamp': datetime.utcnow().isoformat(),
                            'logger': 'unknown',
                            'level': 'INFO',
                            'message': line.strip()
                        })
            
            return logs
            
        except Exception as e:
            logger.error(f"Error getting logs: {e}")
            return []
    
    def export_metrics(self, format: str = 'json') -> str:
        """Export metrics in specified format"""
        try:
            all_metrics = {
                'system': self.get_system_metrics(),
                'application': self.get_application_metrics(),
                'custom': self.metrics,
                'alerts': self.alerts
            }
            
            if format.lower() == 'json':
                return json.dumps(all_metrics, indent=2)
            elif format.lower() == 'csv':
                # Convert to CSV format (simplified)
                csv_lines = ['metric,value,timestamp']
                for category, metrics in all_metrics.items():
                    if isinstance(metrics, dict):
                        for key, value in metrics.items():
                            csv_lines.append(f"{category}.{key},{value},{datetime.utcnow().isoformat()}")
                return '\n'.join(csv_lines)
            else:
                return str(all_metrics)
                
        except Exception as e:
            logger.error(f"Error exporting metrics: {e}")
            return f"Error: {e}"


# Global monitoring instance
monitoring_system = MonitoringSystem()


def create_monitoring_interface():
    """Create Streamlit interface for monitoring"""
    st.title("📊 System Monitoring")
    st.markdown("---")
    
    # Refresh button
    if st.button("🔄 Refresh Metrics"):
        st.rerun()
    
    # System metrics
    st.subheader("🖥️ System Metrics")
    
    system_metrics = monitoring_system.get_system_metrics()
    
    if 'system' in system_metrics:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            cpu_percent = system_metrics['system']['cpu']['percent']
            st.metric("CPU Usage", f"{cpu_percent:.1f}%")
        
        with col2:
            memory_percent = system_metrics['system']['memory']['percent']
            st.metric("Memory Usage", f"{memory_percent:.1f}%")
        
        with col3:
            disk_percent = system_metrics['system']['disk']['percent']
            st.metric("Disk Usage", f"{disk_percent:.1f}%")
        
        with col4:
            uptime = system_metrics['uptime']
            uptime_hours = uptime / 3600
            st.metric("Uptime", f"{uptime_hours:.1f}h")
    
    # Application metrics
    st.subheader("📱 Application Metrics")
    
    app_metrics = monitoring_system.get_application_metrics()
    
    if 'features' in app_metrics:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            sentiment_requests = app_metrics['features']['sentiment_analysis_requests']
            st.metric("Sentiment Requests", sentiment_requests)
        
        with col2:
            emotion_requests = app_metrics['features']['emotion_classification_requests']
            st.metric("Emotion Requests", emotion_requests)
        
        with col3:
            tweets_processed = app_metrics['features']['tweets_processed']
            st.metric("Tweets Processed", tweets_processed)
        
        with col4:
            api_calls = app_metrics['features']['api_calls_made']
            st.metric("API Calls", api_calls)
    
    # Performance metrics
    st.subheader("⚡ Performance Metrics")
    
    if 'performance' in app_metrics:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            avg_sentiment_time = app_metrics['performance']['avg_sentiment_inference_time']
            st.metric("Avg Sentiment Time", f"{avg_sentiment_time:.3f}s")
        
        with col2:
            avg_emotion_time = app_metrics['performance']['avg_emotion_inference_time']
            st.metric("Avg Emotion Time", f"{avg_emotion_time:.3f}s")
        
        with col3:
            error_rate = app_metrics['performance']['error_rate']
            st.metric("Error Rate", f"{error_rate:.1f}%")
        
        with col4:
            success_rate = app_metrics['performance']['success_rate']
            st.metric("Success Rate", f"{success_rate:.1f}%")
    
    # Alerts
    st.subheader("🚨 Alerts")
    
    alerts = monitoring_system.check_alerts()
    
    if alerts:
        for alert in alerts[-5:]:  # Show last 5 alerts
            severity = alert['severity']
            if severity == 'critical':
                st.error(f"🔴 {alert['message']}")
            elif severity == 'warning':
                st.warning(f"🟡 {alert['message']}")
            else:
                st.info(f"🔵 {alert['message']}")
    else:
        st.success("✅ No active alerts")
    
    # Logs
    st.subheader("📋 Recent Logs")
    
    log_level = st.selectbox("Log Level", ["INFO", "WARNING", "ERROR", "DEBUG"])
    log_limit = st.slider("Number of Logs", 10, 100, 50)
    
    logs = monitoring_system.get_logs(log_level, log_limit)
    
    if logs:
        for log in logs[-10:]:  # Show last 10 logs
            st.code(f"[{log['timestamp']}] {log['level']}: {log['message']}")
    else:
        st.info("No logs found")
    
    # Export metrics
    st.subheader("📤 Export Metrics")
    
    export_format = st.selectbox("Export Format", ["json", "csv", "text"])
    
    if st.button("📥 Export Metrics"):
        exported_data = monitoring_system.export_metrics(export_format)
        st.download_button(
            label="Download Metrics",
            data=exported_data,
            file_name=f"metrics_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.{export_format}",
            mime="text/plain"
        )
    
    # Raw metrics
    with st.expander("📊 Raw Metrics Data"):
        st.json({
            'system': system_metrics,
            'application': app_metrics,
            'custom': monitoring_system.metrics,
            'alerts': alerts
        })


if __name__ == "__main__":
    create_monitoring_interface()
