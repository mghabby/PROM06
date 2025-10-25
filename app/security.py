"""
Security configuration and utilities for Emotion-Aware NLP Dashboard
"""

import hashlib
import hmac
import logging
import os
import secrets
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any
from urllib.parse import urlparse

import streamlit as st

# Add the project root to the Python path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from config.settings import get_config

logger = logging.getLogger(__name__)


class SecurityManager:
    """Security manager for the dashboard application"""
    
    def __init__(self):
        """Initialize security manager"""
        self.config = get_config()
        self.secret_key = self._get_secret_key()
        self.allowed_hosts = self._get_allowed_hosts()
        self.csrf_trusted_origins = self._get_csrf_trusted_origins()
        
    def _get_secret_key(self) -> str:
        """Get or generate secret key for security operations"""
        secret_key = os.getenv('SECRET_KEY')
        if not secret_key:
            # Generate a secure random key
            secret_key = secrets.token_urlsafe(32)
            logger.warning("No SECRET_KEY found in environment, generated temporary key")
        return secret_key
    
    def _get_allowed_hosts(self) -> List[str]:
        """Get list of allowed hosts"""
        hosts = os.getenv('ALLOWED_HOSTS', 'localhost,127.0.0.1')
        return [host.strip() for host in hosts.split(',')]
    
    def _get_csrf_trusted_origins(self) -> List[str]:
        """Get list of CSRF trusted origins"""
        origins = os.getenv('CSRF_TRUSTED_ORIGINS', 'http://localhost:8080')
        return [origin.strip() for origin in origins.split(',')]
    
    def validate_request(self, request_headers: Dict[str, str]) -> bool:
        """
        Validate incoming request for security
        
        Args:
            request_headers: Request headers dictionary
            
        Returns:
            True if request is valid, False otherwise
        """
        try:
            # Check host header
            host = request_headers.get('host', '')
            if host and not self._is_allowed_host(host):
                logger.warning(f"Request from disallowed host: {host}")
                return False
            
            # Check origin header for CSRF protection
            origin = request_headers.get('origin', '')
            if origin and not self._is_trusted_origin(origin):
                logger.warning(f"Request from untrusted origin: {origin}")
                return False
            
            # Check referer header
            referer = request_headers.get('referer', '')
            if referer and not self._is_trusted_origin(referer):
                logger.warning(f"Request from untrusted referer: {referer}")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error validating request: {e}")
            return False
    
    def _is_allowed_host(self, host: str) -> bool:
        """Check if host is allowed"""
        # Remove port if present
        hostname = host.split(':')[0]
        return hostname in self.allowed_hosts or any(
            hostname.endswith(allowed) for allowed in self.allowed_hosts
        )
    
    def _is_trusted_origin(self, origin: str) -> bool:
        """Check if origin is trusted"""
        try:
            parsed = urlparse(origin)
            origin_host = parsed.hostname
            if not origin_host:
                return False
            
            return any(
                origin_host == trusted or origin_host.endswith(trusted)
                for trusted in self.csrf_trusted_origins
            )
        except Exception:
            return False
    
    def generate_csrf_token(self, session_id: str) -> str:
        """
        Generate CSRF token for session
        
        Args:
            session_id: Session identifier
            
        Returns:
            CSRF token
        """
        timestamp = str(int(datetime.utcnow().timestamp()))
        message = f"{session_id}:{timestamp}"
        token = hmac.new(
            self.secret_key.encode(),
            message.encode(),
            hashlib.sha256
        ).hexdigest()
        return f"{token}:{timestamp}"
    
    def validate_csrf_token(self, token: str, session_id: str) -> bool:
        """
        Validate CSRF token
        
        Args:
            token: CSRF token to validate
            session_id: Session identifier
            
        Returns:
            True if token is valid, False otherwise
        """
        try:
            if ':' not in token:
                return False
            
            token_hash, timestamp = token.split(':', 1)
            
            # Check token age (max 1 hour)
            token_time = datetime.utcfromtimestamp(int(timestamp))
            if datetime.utcnow() - token_time > timedelta(hours=1):
                return False
            
            # Validate token
            expected_message = f"{session_id}:{timestamp}"
            expected_token = hmac.new(
                self.secret_key.encode(),
                expected_message.encode(),
                hashlib.sha256
            ).hexdigest()
            
            return hmac.compare_digest(token_hash, expected_token)
            
        except Exception as e:
            logger.error(f"Error validating CSRF token: {e}")
            return False
    
    def sanitize_input(self, input_string: str) -> str:
        """
        Sanitize user input to prevent XSS attacks
        
        Args:
            input_string: Input string to sanitize
            
        Returns:
            Sanitized string
        """
        if not isinstance(input_string, str):
            return ""
        
        # Remove potentially dangerous characters
        dangerous_chars = ['<', '>', '"', "'", '&', '\x00']
        for char in dangerous_chars:
            input_string = input_string.replace(char, '')
        
        # Limit length
        if len(input_string) > 1000:
            input_string = input_string[:1000]
        
        return input_string.strip()
    
    def validate_twitter_token(self, token: str) -> bool:
        """
        Validate Twitter Bearer Token format
        
        Args:
            token: Twitter Bearer Token
            
        Returns:
            True if token format is valid, False otherwise
        """
        if not isinstance(token, str):
            return False
        
        # Twitter Bearer Tokens are typically 40+ characters
        if len(token) < 40:
            return False
        
        # Check for valid characters (alphanumeric and some special chars)
        valid_chars = set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_')
        if not all(c in valid_chars for c in token):
            return False
        
        return True
    
    def get_security_headers(self) -> Dict[str, str]:
        """
        Get security headers for HTTP responses
        
        Returns:
            Dictionary of security headers
        """
        return {
            'X-Content-Type-Options': 'nosniff',
            'X-Frame-Options': 'DENY',
            'X-XSS-Protection': '1; mode=block',
            'Strict-Transport-Security': 'max-age=31536000; includeSubDomains',
            'Content-Security-Policy': (
                "default-src 'self'; "
                "script-src 'self' 'unsafe-inline' 'unsafe-eval'; "
                "style-src 'self' 'unsafe-inline'; "
                "img-src 'self' data: https:; "
                "font-src 'self' data:; "
                "connect-src 'self' https:; "
                "frame-ancestors 'none';"
            ),
            'Referrer-Policy': 'strict-origin-when-cross-origin',
            'Permissions-Policy': (
                "geolocation=(), "
                "microphone=(), "
                "camera=(), "
                "payment=(), "
                "usb=(), "
                "magnetometer=(), "
                "gyroscope=(), "
                "speaker=()"
            )
        }
    
    def log_security_event(self, event_type: str, details: Dict[str, Any]) -> None:
        """
        Log security-related events
        
        Args:
            event_type: Type of security event
            details: Event details
        """
        security_log = {
            'timestamp': datetime.utcnow().isoformat(),
            'event_type': event_type,
            'details': details,
            'user_agent': st.get_option('browser.gatherUsageStats'),
            'session_id': getattr(st.session_state, 'session_id', 'unknown')
        }
        
        logger.warning(f"Security event: {security_log}")


# Global security manager instance
security_manager = SecurityManager()


def create_security_interface():
    """Create Streamlit interface for security settings"""
    st.title("🔒 Security Configuration")
    st.markdown("---")
    
    # Security status
    st.subheader("🛡️ Security Status")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Secret Key", "✅ Configured" if security_manager.secret_key else "❌ Missing")
        st.metric("Allowed Hosts", len(security_manager.allowed_hosts))
        st.metric("CSRF Protection", "✅ Enabled")
    
    with col2:
        st.metric("Twitter Token", "✅ Valid" if security_manager.validate_twitter_token(
            os.getenv('TWITTER_BEARER_TOKEN', '')
        ) else "❌ Invalid/Missing")
        st.metric("Security Headers", "✅ Configured")
        st.metric("Input Sanitization", "✅ Enabled")
    
    # Security headers
    st.subheader("📋 Security Headers")
    headers = security_manager.get_security_headers()
    
    for header, value in headers.items():
        st.code(f"{header}: {value}")
    
    # Allowed hosts
    st.subheader("🌐 Allowed Hosts")
    for host in security_manager.allowed_hosts:
        st.write(f"• {host}")
    
    # CSRF trusted origins
    st.subheader("🔗 CSRF Trusted Origins")
    for origin in security_manager.csrf_trusted_origins:
        st.write(f"• {origin}")
    
    # Security recommendations
    st.subheader("💡 Security Recommendations")
    st.markdown("""
    **For Production Deployment:**
    
    1. **Set Strong Secret Key**: Use `fly secrets set SECRET_KEY=your_strong_key`
    2. **Configure Allowed Hosts**: Set `ALLOWED_HOSTS=yourdomain.com,*.fly.dev`
    3. **Enable HTTPS**: Fly.io automatically provides HTTPS
    4. **Regular Updates**: Keep dependencies updated
    5. **Monitor Logs**: Watch for security events in logs
    6. **Backup Data**: Regular backups of important data
    7. **Access Control**: Limit admin access to necessary personnel
    """)
    
    # Test security features
    if st.button("🧪 Test Security Features"):
        # Test CSRF token generation
        test_session_id = "test_session_123"
        csrf_token = security_manager.generate_csrf_token(test_session_id)
        
        # Test CSRF token validation
        is_valid = security_manager.validate_csrf_token(csrf_token, test_session_id)
        
        st.success(f"CSRF Token Generated: {csrf_token[:20]}...")
        st.success(f"CSRF Token Validation: {'✅ Valid' if is_valid else '❌ Invalid'}")
        
        # Test input sanitization
        test_input = "<script>alert('xss')</script>Hello World"
        sanitized = security_manager.sanitize_input(test_input)
        st.success(f"Input Sanitization: '{test_input}' → '{sanitized}'")


if __name__ == "__main__":
    create_security_interface()
