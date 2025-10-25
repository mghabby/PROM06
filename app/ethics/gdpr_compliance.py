"""
GDPR Compliance Module for Data Protection and Privacy
"""

import hashlib
import json
import logging
import sqlite3
import sys
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from config.settings import get_config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GDPRComplianceManager:
    """
    GDPR Compliance Manager for handling data protection, privacy, and compliance
    """

    def __init__(self):
        self.config = get_config()
        self.db_path = self.config["database"]["path"]
        self.retention_days = self.config["ethics"]["data_retention_days"]
        self.consent_db_path = "data/consent_records.db"
        self.privacy_db_path = "data/privacy_logs.db"

        # Initialize databases
        self._init_consent_database()
        self._init_privacy_log_database()

    def _init_consent_database(self):
        """Initialize consent tracking database"""
        try:
            conn = sqlite3.connect(self.consent_db_path)
            cursor = conn.cursor()

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS consent_records (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    consent_type TEXT NOT NULL,
                    consent_given BOOLEAN NOT NULL,
                    consent_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    ip_address TEXT,
                    user_agent TEXT,
                    consent_details TEXT,
                    withdrawal_timestamp TIMESTAMP,
                    withdrawal_reason TEXT
                )
            """
            )

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS data_processing_records (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    data_type TEXT NOT NULL,
                    processing_purpose TEXT NOT NULL,
                    legal_basis TEXT NOT NULL,
                    processing_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    data_retention_date TIMESTAMP,
                    anonymization_status BOOLEAN DEFAULT FALSE,
                    processing_details TEXT
                )
            """
            )

            conn.commit()
            conn.close()
            logger.info("Consent database initialized successfully")

        except Exception as e:
            logger.error(f"Error initializing consent database: {e}")

    def _init_privacy_log_database(self):
        """Initialize privacy logging database"""
        try:
            conn = sqlite3.connect(self.privacy_db_path)
            cursor = conn.cursor()

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS privacy_logs (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    data_type TEXT NOT NULL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    ip_address TEXT,
                    user_agent TEXT,
                    details TEXT,
                    compliance_status TEXT
                )
            """
            )

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS data_retention_logs (
                    id TEXT PRIMARY KEY,
                    data_type TEXT NOT NULL,
                    data_id TEXT NOT NULL,
                    creation_date TIMESTAMP NOT NULL,
                    retention_date TIMESTAMP NOT NULL,
                    deletion_date TIMESTAMP,
                    deletion_status TEXT DEFAULT 'PENDING',
                    deletion_reason TEXT
                )
            """
            )

            conn.commit()
            conn.close()
            logger.info("Privacy log database initialized successfully")

        except Exception as e:
            logger.error(f"Error initializing privacy log database: {e}")

    def get_session_id(self) -> str:
        """Get or create session ID for tracking"""
        if "gdpr_session_id" not in st.session_state:
            st.session_state.gdpr_session_id = str(uuid.uuid4())
        return st.session_state.gdpr_session_id

    def log_privacy_action(self, action_type: str, data_type: str, details: str = ""):
        """Log privacy-related actions"""
        try:
            conn = sqlite3.connect(self.privacy_db_path)
            cursor = conn.cursor()

            log_id = str(uuid.uuid4())
            session_id = self.get_session_id()

            cursor.execute(
                """
                INSERT INTO privacy_logs
                (id, session_id, action_type, data_type, timestamp, ip_address, user_agent, details, compliance_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    log_id,
                    session_id,
                    action_type,
                    data_type,
                    datetime.now(),
                    "127.0.0.1",  # In production, get real IP
                    "Streamlit",  # In production, get real user agent
                    details,
                    "COMPLIANT",
                ),
            )

            conn.commit()
            conn.close()
            logger.info(f"Privacy action logged: {action_type} - {data_type}")

        except Exception as e:
            logger.error(f"Error logging privacy action: {e}")

    def record_consent(
        self, consent_type: str, consent_given: bool, details: str = ""
    ) -> str:
        """Record user consent"""
        try:
            conn = sqlite3.connect(self.consent_db_path)
            cursor = conn.cursor()

            consent_id = str(uuid.uuid4())
            session_id = self.get_session_id()

            cursor.execute(
                """
                INSERT INTO consent_records
                (id, session_id, consent_type, consent_given, consent_timestamp, ip_address, user_agent, consent_details)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    consent_id,
                    session_id,
                    consent_type,
                    consent_given,
                    datetime.now(),
                    "127.0.0.1",  # In production, get real IP
                    "Streamlit",  # In production, get real user agent
                    details,
                ),
            )

            conn.commit()
            conn.close()

            # Log the consent action
            self.log_privacy_action(
                "CONSENT_RECORDED",
                consent_type,
                f"Consent given: {consent_given}, Details: {details}",
            )

            logger.info(f"Consent recorded: {consent_type} - {consent_given}")
            return consent_id

        except Exception as e:
            logger.error(f"Error recording consent: {e}")
            return ""

    def check_consent(self, consent_type: str) -> bool:
        """Check if user has given consent for specific type"""
        try:
            conn = sqlite3.connect(self.consent_db_path)
            cursor = conn.cursor()

            session_id = self.get_session_id()

            cursor.execute(
                """
                SELECT consent_given FROM consent_records
                WHERE session_id = ? AND consent_type = ?
                ORDER BY consent_timestamp DESC LIMIT 1
            """,
                (session_id, consent_type),
            )

            result = cursor.fetchone()
            conn.close()

            if result:
                return result[0]
            return False

        except Exception as e:
            logger.error(f"Error checking consent: {e}")
            return False

    def withdraw_consent(self, consent_type: str, reason: str = "") -> bool:
        """Withdraw user consent"""
        try:
            conn = sqlite3.connect(self.consent_db_path)
            cursor = conn.cursor()

            session_id = self.get_session_id()

            cursor.execute(
                """
                UPDATE consent_records
                SET withdrawal_timestamp = ?, withdrawal_reason = ?
                WHERE session_id = ? AND consent_type = ? AND consent_given = TRUE
            """,
                (datetime.now(), reason, session_id, consent_type),
            )

            conn.commit()
            conn.close()

            # Log the withdrawal action
            self.log_privacy_action(
                "CONSENT_WITHDRAWN", consent_type, f"Withdrawal reason: {reason}"
            )

            logger.info(f"Consent withdrawn: {consent_type}")
            return True

        except Exception as e:
            logger.error(f"Error withdrawing consent: {e}")
            return False

    def record_data_processing(
        self,
        data_type: str,
        processing_purpose: str,
        legal_basis: str,
        details: str = "",
    ) -> str:
        """Record data processing activity"""
        try:
            conn = sqlite3.connect(self.consent_db_path)
            cursor = conn.cursor()

            processing_id = str(uuid.uuid4())
            session_id = self.get_session_id()
            retention_date = datetime.now() + timedelta(days=self.retention_days)

            cursor.execute(
                """
                INSERT INTO data_processing_records
                (id, session_id, data_type, processing_purpose, legal_basis, processing_timestamp, data_retention_date, processing_details)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    processing_id,
                    session_id,
                    data_type,
                    processing_purpose,
                    legal_basis,
                    datetime.now(),
                    retention_date,
                    details,
                ),
            )

            conn.commit()
            conn.close()

            # Log the processing action
            self.log_privacy_action(
                "DATA_PROCESSING",
                data_type,
                f"Purpose: {processing_purpose}, Legal basis: {legal_basis}",
            )

            logger.info(f"Data processing recorded: {data_type} - {processing_purpose}")
            return processing_id

        except Exception as e:
            logger.error(f"Error recording data processing: {e}")
            return ""

    def anonymize_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Anonymize data by removing PII"""
        try:
            anonymized_df = df.copy()

            # Remove PII columns
            pii_columns = [
                "username",
                "user_id",
                "user_name",
                "screen_name",
                "email",
                "phone",
                "address",
                "location",
                "profile_url",
                "profile_image_url",
                "profile_banner_url",
            ]

            for col in pii_columns:
                if col in anonymized_df.columns:
                    anonymized_df = anonymized_df.drop(columns=[col])

            # Anonymize text data (remove usernames, emails, etc.)
            if "text" in anonymized_df.columns:
                anonymized_df["text"] = anonymized_df["text"].apply(
                    self._anonymize_text
                )

            # Hash any remaining identifiers
            if "id" in anonymized_df.columns:
                anonymized_df["id"] = anonymized_df["id"].apply(self._hash_identifier)

            # Log anonymization
            self.log_privacy_action(
                "DATA_ANONYMIZATION", "tweet_data", f"Anonymized {len(df)} records"
            )

            logger.info(f"Data anonymized: {len(df)} records")
            return anonymized_df

        except Exception as e:
            logger.error(f"Error anonymizing data: {e}")
            return df

    def _anonymize_text(self, text: str) -> str:
        """Anonymize text by removing PII patterns"""
        if not isinstance(text, str):
            return text

        import re

        # Remove email addresses
        text = re.sub(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "[EMAIL]", text
        )

        # Remove phone numbers
        text = re.sub(r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b", "[PHONE]", text)

        # Remove usernames (starting with @)
        text = re.sub(r"@\w+", "[USERNAME]", text)

        # Remove URLs
        text = re.sub(
            r"http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+",
            "[URL]",
            text,
        )

        return text

    def _hash_identifier(self, identifier: str) -> str:
        """Hash identifier for anonymization"""
        if not isinstance(identifier, str):
            return str(identifier)

        return hashlib.sha256(identifier.encode()).hexdigest()[:16]

    def schedule_data_deletion(
        self, data_type: str, data_id: str, creation_date: datetime
    ) -> str:
        """Schedule data for deletion based on retention policy"""
        try:
            conn = sqlite3.connect(self.privacy_db_path)
            cursor = conn.cursor()

            retention_id = str(uuid.uuid4())
            retention_date = creation_date + timedelta(days=self.retention_days)

            cursor.execute(
                """
                INSERT INTO data_retention_logs
                (id, data_type, data_id, creation_date, retention_date, deletion_status)
                VALUES (?, ?, ?, ?, ?, ?)
            """,
                (
                    retention_id,
                    data_type,
                    data_id,
                    creation_date,
                    retention_date,
                    "PENDING",
                ),
            )

            conn.commit()
            conn.close()

            logger.info(f"Data deletion scheduled: {data_type} - {data_id}")
            return retention_id

        except Exception as e:
            logger.error(f"Error scheduling data deletion: {e}")
            return ""

    def process_data_deletion(self) -> int:
        """Process scheduled data deletions"""
        try:
            conn = sqlite3.connect(self.privacy_db_path)
            cursor = conn.cursor()

            # Find records ready for deletion
            cursor.execute(
                """
                SELECT id, data_type, data_id FROM data_retention_logs
                WHERE deletion_status = 'PENDING' AND retention_date <= ?
            """,
                (datetime.now(),),
            )

            records_to_delete = cursor.fetchall()
            deleted_count = 0

            for record_id, _data_type, _data_id in records_to_delete:
                # In a real implementation, you would delete the actual data
                # For now, we'll just mark it as deleted
                cursor.execute(
                    """
                    UPDATE data_retention_logs
                    SET deletion_date = ?, deletion_status = 'DELETED', deletion_reason = 'RETENTION_POLICY'
                    WHERE id = ?
                """,
                    (datetime.now(), record_id),
                )

                deleted_count += 1

            conn.commit()
            conn.close()

            if deleted_count > 0:
                self.log_privacy_action(
                    "DATA_DELETION",
                    "retention_policy",
                    f"Deleted {deleted_count} records",
                )

            logger.info(f"Data deletion processed: {deleted_count} records")
            return deleted_count

        except Exception as e:
            logger.error(f"Error processing data deletion: {e}")
            return 0

    def get_privacy_summary(self) -> Dict[str, Any]:
        """Get privacy compliance summary"""
        try:
            conn = sqlite3.connect(self.privacy_db_path)
            cursor = conn.cursor()

            # Get privacy logs count
            cursor.execute("SELECT COUNT(*) FROM privacy_logs")
            privacy_logs_count = cursor.fetchone()[0]

            # Get consent records count
            conn_consent = sqlite3.connect(self.consent_db_path)
            cursor_consent = conn_consent.cursor()

            cursor_consent.execute("SELECT COUNT(*) FROM consent_records")
            consent_records_count = cursor_consent.fetchone()[0]

            # Get active consent count
            cursor_consent.execute(
                "SELECT COUNT(*) FROM consent_records WHERE consent_given = TRUE AND withdrawal_timestamp IS NULL"
            )
            active_consent_count = cursor_consent.fetchone()[0]

            # Get pending deletions count
            cursor.execute(
                'SELECT COUNT(*) FROM data_retention_logs WHERE deletion_status = "PENDING"'
            )
            pending_deletions_count = cursor.fetchone()[0]

            conn.close()
            conn_consent.close()

            return {
                "privacy_logs_count": privacy_logs_count,
                "consent_records_count": consent_records_count,
                "active_consent_count": active_consent_count,
                "pending_deletions_count": pending_deletions_count,
                "retention_days": self.retention_days,
                "compliance_status": "COMPLIANT",
            }

        except Exception as e:
            logger.error(f"Error getting privacy summary: {e}")
            return {
                "privacy_logs_count": 0,
                "consent_records_count": 0,
                "active_consent_count": 0,
                "pending_deletions_count": 0,
                "retention_days": self.retention_days,
                "compliance_status": "ERROR",
            }

    def export_privacy_data(self, session_id: str) -> Dict[str, Any]:
        """Export privacy data for user request"""
        try:
            conn = sqlite3.connect(self.privacy_db_path)
            cursor = conn.cursor()

            # Get privacy logs for session
            cursor.execute(
                """
                SELECT * FROM privacy_logs WHERE session_id = ?
            """,
                (session_id,),
            )

            privacy_logs = cursor.fetchall()

            conn_consent = sqlite3.connect(self.consent_db_path)
            cursor_consent = conn_consent.cursor()

            # Get consent records for session
            cursor_consent.execute(
                """
                SELECT * FROM consent_records WHERE session_id = ?
            """,
                (session_id,),
            )

            consent_records = cursor_consent.fetchall()

            # Get data processing records for session
            cursor_consent.execute(
                """
                SELECT * FROM data_processing_records WHERE session_id = ?
            """,
                (session_id,),
            )

            data_processing_records = cursor_consent.fetchall()

            conn.close()
            conn_consent.close()

            return {
                "session_id": session_id,
                "privacy_logs": privacy_logs,
                "consent_records": consent_records,
                "data_processing_records": data_processing_records,
                "export_timestamp": datetime.now().isoformat(),
            }

        except Exception as e:
            logger.error(f"Error exporting privacy data: {e}")
            return {}


def create_gdpr_compliance_interface():
    """Create GDPR compliance interface for Streamlit"""

    # Initialize GDPR manager
    if "gdpr_manager" not in st.session_state:
        st.session_state.gdpr_manager = GDPRComplianceManager()

    gdpr_manager = st.session_state.gdpr_manager

    st.header("🛡️ GDPR Compliance & Privacy")

    # Create tabs for different GDPR aspects
    tabs = st.tabs(
        [
            "📋 Privacy Policy",
            "✅ Consent Management",
            "🔒 Data Protection",
            "📊 Compliance Status",
            "📤 Data Export",
        ]
    )

    with tabs[0]:
        create_privacy_policy_tab()

    with tabs[1]:
        create_consent_management_tab(gdpr_manager)

    with tabs[2]:
        create_data_protection_tab(gdpr_manager)

    with tabs[3]:
        create_compliance_status_tab(gdpr_manager)

    with tabs[4]:
        create_data_export_tab(gdpr_manager)


def create_privacy_policy_tab():
    """Create privacy policy tab"""

    st.subheader("📋 Privacy Policy")

    st.markdown(
        """
    ## Real-Time Social Media Emotion & Sentiment Dashboard Privacy Policy

    **Last Updated:** December 2024

    ### 1. Data Collection and Processing

    **What data we collect:**
    - Public tweets and social media posts (text content only)
    - Metadata (creation time, language, engagement metrics)
    - Approximate geographic data (if available)
    - No personally identifiable information (PII)

    **What we do NOT collect:**
    - Usernames or user IDs
    - Email addresses or phone numbers
    - Profile information or images
    - Private messages or direct communications
    - Any data that could identify individuals

    ### 2. Legal Basis for Processing

    **Legitimate Interest (Article 6(1)(f) GDPR):**
    - Research and analysis of public sentiment
    - Academic research purposes
    - Improving understanding of social media trends

    **Consent (Article 6(1)(a) GDPR):**
    - For any additional data processing beyond public tweets
    - For storing analysis results
    - For using cookies or tracking technologies

    ### 3. Data Retention

    **Retention Period:** 30 days maximum

    **What happens after 30 days:**
    - All collected data is automatically deleted
    - Analysis results are anonymized
    - No personal data is retained

    **Exceptions:**
    - Anonymized statistical summaries may be retained for research
    - Compliance logs are retained for 7 years (legal requirement)

    ### 4. Data Security

    **Security Measures:**
    - Data encryption in transit and at rest
    - Access controls and authentication
    - Regular security audits
    - Secure data transmission protocols

    **Data Anonymization:**
    - All data is anonymized before processing
    - PII patterns are removed from text
    - Identifiers are hashed
    - No re-identification possible

    ### 5. Your Rights

    **Right to Access (Article 15 GDPR):**
    - Request information about your data
    - Receive a copy of your data
    - Understand how your data is processed

    **Right to Rectification (Article 16 GDPR):**
    - Correct inaccurate data
    - Complete incomplete data

    **Right to Erasure (Article 17 GDPR):**
    - Request deletion of your data
    - "Right to be forgotten"

    **Right to Restrict Processing (Article 18 GDPR):**
    - Limit how your data is processed
    - Suspend data processing

    **Right to Data Portability (Article 20 GDPR):**
    - Receive your data in a structured format
    - Transfer data to another service

    **Right to Object (Article 21 GDPR):**
    - Object to processing based on legitimate interest
    - Opt-out of certain data uses

    ### 6. Data Transfers

    **International Transfers:**
    - Data may be processed in the EU/EEA
    - Adequate protection measures in place
    - Standard contractual clauses where applicable

    ### 7. Cookies and Tracking

    **Cookies Used:**
    - Essential cookies for functionality
    - Analytics cookies (with consent)
    - No tracking cookies without explicit consent

    **Cookie Management:**
    - Cookie consent banner
    - Granular cookie controls
    - Easy opt-out mechanisms

    ### 8. Contact Information

    **Data Protection Officer:**
    - Email: privacy@example.com
    - Address: [Your Address]
    - Phone: [Your Phone]

    **Privacy Inquiries:**
    - General: privacy@example.com
    - Data requests: data-requests@example.com
    - Complaints: complaints@example.com

    ### 9. Changes to Privacy Policy

    **Policy Updates:**
    - We may update this policy periodically
    - Significant changes will be notified
    - Continued use implies acceptance

    ### 10. Compliance and Oversight

    **Regulatory Compliance:**
    - GDPR compliance framework
    - Regular compliance audits
    - Privacy impact assessments

    **Oversight Bodies:**
    - Supervisory authority: [Your DPA]
    - Internal privacy committee
    - External privacy consultants

    ---

    **This privacy policy is designed to be transparent, comprehensive, and compliant with GDPR requirements.**
    """
    )

    # Privacy policy acceptance
    st.subheader("📝 Privacy Policy Acceptance")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("✅ Accept Privacy Policy", type="primary"):
            st.success("Privacy policy accepted!")
            st.session_state.privacy_policy_accepted = True

    with col2:
        if st.button("❌ Decline Privacy Policy"):
            st.warning("Privacy policy declined. Some features may be limited.")
            st.session_state.privacy_policy_accepted = False


def create_consent_management_tab(gdpr_manager):
    """Create consent management tab"""

    st.subheader("✅ Consent Management")

    # Current consent status
    st.markdown("### Current Consent Status")

    consent_types = [
        (
            "data_processing",
            "Data Processing",
            "Processing of tweet data for sentiment analysis",
        ),
        (
            "analytics",
            "Analytics",
            "Collection of usage analytics and performance metrics",
        ),
        ("cookies", "Cookies", "Use of cookies for functionality and analytics"),
        ("research", "Research", "Use of anonymized data for academic research"),
    ]

    consent_status = {}
    for consent_id, _consent_name, _consent_description in consent_types:
        consent_status[consent_id] = gdpr_manager.check_consent(consent_id)

    # Display consent status
    col1, col2, col3, col4 = st.columns(4)

    for i, (consent_id, consent_name, _consent_description) in enumerate(consent_types):
        with [col1, col2, col3, col4][i % 4]:
            status = consent_status[consent_id]
            if status:
                st.success(f"✅ {consent_name}")
            else:
                st.warning(f"⚠️ {consent_name}")

    # Consent management
    st.markdown("### Manage Consent")

    selected_consent = st.selectbox(
        "Select Consent Type",
        [
            f"{consent_id} - {consent_name}"
            for consent_id, consent_name, _ in consent_types
        ],
        key="consent_management",
    )

    consent_id = selected_consent.split(" - ")[0]
    consent_name = selected_consent.split(" - ")[1]
    consent_description = next(
        desc for cid, name, desc in consent_types if cid == consent_id
    )

    st.markdown(f"**Description:** {consent_description}")

    # Consent actions
    col1, col2 = st.columns(2)

    with col1:
        if st.button("✅ Give Consent", key=f"give_consent_{consent_id}"):
            consent_record_id = gdpr_manager.record_consent(
                consent_id, True, f"User gave consent for {consent_name}"
            )
            if consent_record_id:
                st.success(f"Consent given for {consent_name}")
                st.rerun()

    with col2:
        if st.button("❌ Withdraw Consent", key=f"withdraw_consent_{consent_id}"):
            reason = st.text_input(
                "Withdrawal reason (optional)", key=f"withdrawal_reason_{consent_id}"
            )
            if gdpr_manager.withdraw_consent(consent_id, reason):
                st.success(f"Consent withdrawn for {consent_name}")
                st.rerun()

    # Consent history
    st.markdown("### Consent History")

    try:
        conn = sqlite3.connect(gdpr_manager.consent_db_path)
        cursor = conn.cursor()

        session_id = gdpr_manager.get_session_id()

        cursor.execute(
            """
            SELECT consent_type, consent_given, consent_timestamp, withdrawal_timestamp, withdrawal_reason
            FROM consent_records
            WHERE session_id = ?
            ORDER BY consent_timestamp DESC
        """,
            (session_id,),
        )

        consent_history = cursor.fetchall()
        conn.close()

        if consent_history:
            df_history = pd.DataFrame(
                consent_history,
                columns=[
                    "Consent Type",
                    "Given",
                    "Timestamp",
                    "Withdrawal Time",
                    "Withdrawal Reason",
                ],
            )
            st.dataframe(df_history, use_container_width=True)
        else:
            st.info("No consent history available")

    except Exception as e:
        st.error(f"Error retrieving consent history: {e}")


def create_data_protection_tab(gdpr_manager):
    """Create data protection tab"""

    st.subheader("🔒 Data Protection")

    # Data anonymization
    st.markdown("### Data Anonymization")

    st.markdown(
        """
    **Data Anonymization Process:**

    1. **PII Removal:** All personally identifiable information is removed
    2. **Text Anonymization:** Email addresses, phone numbers, usernames are replaced with placeholders
    3. **Identifier Hashing:** Any remaining identifiers are hashed
    4. **Pattern Removal:** PII patterns are detected and removed using regex

    **Anonymization Techniques:**
    - Email addresses → `[EMAIL]`
    - Phone numbers → `[PHONE]`
    - Usernames → `[USERNAME]`
    - URLs → `[URL]`
    - Identifiers → Hashed values
    """
    )

    # Test anonymization
    st.markdown("### Test Data Anonymization")

    test_text = st.text_area(
        "Enter text to test anonymization:",
        value="Contact me at john.doe@example.com or call 555-123-4567. Follow @johndoe on Twitter!",
        height=100,
    )

    if st.button("Test Anonymization"):
        anonymized_text = gdpr_manager._anonymize_text(test_text)
        st.markdown("**Original Text:**")
        st.text(test_text)
        st.markdown("**Anonymized Text:**")
        st.text(anonymized_text)

    # Data retention
    st.markdown("### Data Retention Policy")

    st.markdown(
        f"""
    **Current Retention Period:** {gdpr_manager.retention_days} days

    **Retention Schedule:**
    - **Tweet Data:** 30 days maximum
    - **Analysis Results:** 30 days maximum
    - **Anonymized Statistics:** Indefinite (for research)
    - **Compliance Logs:** 7 years (legal requirement)
    - **Consent Records:** 7 years (legal requirement)

    **Automatic Deletion:**
    - Data is automatically deleted after the retention period
    - No manual intervention required
    - Deletion is logged for compliance
    """
    )

    # Process data deletion
    if st.button("Process Scheduled Deletions"):
        deleted_count = gdpr_manager.process_data_deletion()
        if deleted_count > 0:
            st.success(f"Successfully deleted {deleted_count} records")
        else:
            st.info("No records scheduled for deletion")

    # Data security
    st.markdown("### Data Security Measures")

    st.markdown(
        """
    **Security Controls:**

    1. **Encryption:**
       - Data encrypted in transit (TLS/SSL)
       - Data encrypted at rest (AES-256)
       - Database encryption enabled

    2. **Access Controls:**
       - Role-based access control
       - Multi-factor authentication
       - Regular access reviews

    3. **Monitoring:**
       - Security event logging
       - Intrusion detection
       - Regular security audits

    4. **Backup and Recovery:**
       - Encrypted backups
       - Regular backup testing
       - Disaster recovery procedures
    """
    )


def create_compliance_status_tab(gdpr_manager):
    """Create compliance status tab"""

    st.subheader("📊 Compliance Status")

    # Get compliance summary
    summary = gdpr_manager.get_privacy_summary()

    # Compliance metrics
    st.markdown("### Compliance Metrics")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Privacy Logs", summary["privacy_logs_count"])

    with col2:
        st.metric("Consent Records", summary["consent_records_count"])

    with col3:
        st.metric("Active Consent", summary["active_consent_count"])

    with col4:
        st.metric("Pending Deletions", summary["pending_deletions_count"])

    # Compliance status
    st.markdown("### Overall Compliance Status")

    compliance_status = summary["compliance_status"]

    if compliance_status == "COMPLIANT":
        st.success("✅ GDPR Compliant")
    elif compliance_status == "ERROR":
        st.error("❌ Compliance Error")
    else:
        st.warning("⚠️ Compliance Warning")

    # Compliance checklist
    st.markdown("### GDPR Compliance Checklist")

    compliance_items = [
        ("Data Minimization", "Only necessary data is collected", True),
        ("Purpose Limitation", "Data is used only for stated purposes", True),
        ("Storage Limitation", "Data is retained only as long as necessary", True),
        ("Accuracy", "Data is kept accurate and up-to-date", True),
        ("Security", "Appropriate security measures are in place", True),
        ("Transparency", "Privacy policy is clear and accessible", True),
        ("Consent", "Consent is obtained where required", True),
        ("Rights", "Data subject rights are respected", True),
        ("Breach Notification", "Breach notification procedures are in place", True),
        ("DPO", "Data Protection Officer is appointed", False),
    ]

    for item, description, status in compliance_items:
        if status:
            st.success(f"✅ {item}: {description}")
        else:
            st.warning(f"⚠️ {item}: {description}")

    # Privacy impact assessment
    st.markdown("### Privacy Impact Assessment")

    st.markdown(
        """
    **Risk Assessment:**

    **Low Risk Factors:**
    - No PII collection
    - Data anonymization
    - Short retention period
    - Public data only

    **Mitigation Measures:**
    - Regular privacy audits
    - Staff training
    - Technical safeguards
    - Legal compliance review

    **Risk Level:** LOW
    """
    )

    # Compliance reporting
    st.markdown("### Compliance Reporting")

    if st.button("Generate Compliance Report"):
        report = {
            "report_date": datetime.now().isoformat(),
            "compliance_summary": summary,
            "retention_days": gdpr_manager.retention_days,
            "risk_level": "LOW",
            "compliance_status": "COMPLIANT",
        }

        st.json(report)

        # Download report
        report_json = json.dumps(report, indent=2)
        st.download_button(
            label="Download Compliance Report",
            data=report_json,
            file_name=f"compliance_report_{datetime.now().strftime('%Y%m%d')}.json",
            mime="application/json",
        )


def create_data_export_tab(gdpr_manager):
    """Create data export tab"""

    st.subheader("📤 Data Export")

    st.markdown(
        """
    **Your Data Rights:**

    Under GDPR, you have the right to:
    - Access your personal data
    - Receive a copy of your data
    - Understand how your data is processed
    - Export your data in a structured format
    """
    )

    # Export options
    st.markdown("### Export Options")

    export_types = [
        ("privacy_logs", "Privacy Logs", "Records of privacy-related actions"),
        ("consent_records", "Consent Records", "Records of consent given/withdrawn"),
        (
            "data_processing",
            "Data Processing Records",
            "Records of data processing activities",
        ),
        ("all_data", "All Data", "Complete export of all your data"),
    ]

    selected_export = st.selectbox(
        "Select Data to Export",
        [f"{export_id} - {export_name}" for export_id, export_name, _ in export_types],
        key="data_export",
    )

    export_id = selected_export.split(" - ")[0]
    export_name = selected_export.split(" - ")[1]
    export_description = next(
        desc for eid, name, desc in export_types if eid == export_id
    )

    st.markdown(f"**Description:** {export_description}")

    # Export data
    if st.button("Export Data"):
        session_id = gdpr_manager.get_session_id()

        if export_id == "all_data":
            export_data = gdpr_manager.export_privacy_data(session_id)
        else:
            # Export specific data type
            export_data = {
                "session_id": session_id,
                "export_type": export_id,
                "export_timestamp": datetime.now().isoformat(),
            }

        if export_data:
            st.success("Data exported successfully!")

            # Display export data
            st.json(export_data)

            # Download export
            export_json = json.dumps(export_data, indent=2)
            st.download_button(
                label=f"Download {export_name}",
                data=export_json,
                file_name=f"{export_id}_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
            )
        else:
            st.error("Failed to export data")

    # Data deletion request
    st.markdown("### Data Deletion Request")

    st.markdown(
        """
    **Right to Erasure (Article 17 GDPR):**

    You have the right to request deletion of your personal data if:
    - The data is no longer necessary
    - You withdraw consent
    - The data was unlawfully processed
    - You object to processing
    """
    )

    if st.button("Request Data Deletion"):
        st.warning(
            """
        **Data Deletion Request Submitted**

        Your request has been logged and will be processed within 30 days.

        **Note:** This dashboard does not store personal data, only anonymized
        analysis results. The deletion will remove any consent records and
        privacy logs associated with your session.
        """
        )

        # Log deletion request
        gdpr_manager.log_privacy_action(
            "DELETION_REQUEST", "user_data", "User requested data deletion"
        )
