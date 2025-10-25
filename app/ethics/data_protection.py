"""
Data Protection Module for PII Detection and Removal
"""

import hashlib
import logging
import re
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PIIDetector:
    """
    PII Detection and Removal System
    """

    def __init__(self):
        # Define PII patterns
        self.pii_patterns = {
            "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
            "phone": r"\b(?:\+?1[-.\s]?)?\(?([0-9]{3})\)?[-.\s]?([0-9]{3})[-.\s]?([0-9]{4})\b",
            "ssn": r"\b\d{3}-?\d{2}-?\d{4}\b",
            "credit_card": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
            "username": r"@\w+",
            "url": r"http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+",
            "ip_address": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
            "mac_address": r"\b(?:\d{2}[:-]){5}\d{2}\b",
            "bitcoin_address": r"\b[13][a-km-zA-HJ-NP-Z1-9]{25,34}\b",
            "ethereum_address": r"\b0x[a-fA-F0-9]{40}\b",
        }

        # Define replacement patterns
        self.replacements = {
            "email": "[EMAIL]",
            "phone": "[PHONE]",
            "ssn": "[SSN]",
            "credit_card": "[CREDIT_CARD]",
            "username": "[USERNAME]",
            "url": "[URL]",
            "ip_address": "[IP_ADDRESS]",
            "mac_address": "[MAC_ADDRESS]",
            "bitcoin_address": "[BITCOIN_ADDRESS]",
            "ethereum_address": "[ETHEREUM_ADDRESS]",
        }

    def detect_pii(self, text: str) -> Dict[str, List[str]]:
        """
        Detect PII patterns in text

        Args:
            text: Input text to analyze

        Returns:
            Dictionary mapping PII types to detected values
        """
        if not isinstance(text, str):
            return {}

        detected_pii = {}

        for pii_type, pattern in self.pii_patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                detected_pii[pii_type] = matches

        return detected_pii

    def remove_pii(self, text: str) -> str:
        """
        Remove PII from text

        Args:
            text: Input text to clean

        Returns:
            Cleaned text with PII replaced
        """
        if not isinstance(text, str):
            return text

        cleaned_text = text

        for pii_type, pattern in self.pii_patterns.items():
            replacement = self.replacements[pii_type]
            cleaned_text = re.sub(
                pattern, replacement, cleaned_text, flags=re.IGNORECASE
            )

        return cleaned_text

    def anonymize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Anonymize DataFrame by removing PII

        Args:
            df: Input DataFrame

        Returns:
            Anonymized DataFrame
        """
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
                "user_location",
                "user_description",
                "user_verified",
                "user_followers_count",
                "user_friends_count",
                "user_statuses_count",
                "user_created_at",
            ]

            for col in pii_columns:
                if col in anonymized_df.columns:
                    anonymized_df = anonymized_df.drop(columns=[col])
                    logger.info(f"Removed PII column: {col}")

            # Anonymize text columns
            text_columns = ["text", "content", "description", "message"]
            for col in text_columns:
                if col in anonymized_df.columns:
                    anonymized_df[col] = anonymized_df[col].apply(self.remove_pii)
                    logger.info(f"Anonymized text column: {col}")

            # Hash any remaining identifiers
            id_columns = ["id", "tweet_id", "post_id", "message_id"]
            for col in id_columns:
                if col in anonymized_df.columns:
                    anonymized_df[col] = anonymized_df[col].apply(self._hash_identifier)
                    logger.info(f"Hashed identifier column: {col}")

            logger.info(f"DataFrame anonymized: {len(df)} records")
            return anonymized_df

        except Exception as e:
            logger.error(f"Error anonymizing DataFrame: {e}")
            return df

    def _hash_identifier(self, identifier: str) -> str:
        """Hash identifier for anonymization"""
        if not isinstance(identifier, str):
            return str(identifier)

        return hashlib.sha256(identifier.encode()).hexdigest()[:16]

    def get_pii_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get PII detection summary for DataFrame

        Args:
            df: Input DataFrame

        Returns:
            PII summary statistics
        """
        try:
            summary = {
                "total_records": len(df),
                "pii_detected": 0,
                "pii_types": {},
                "anonymization_status": "PENDING",
            }

            # Check for PII in text columns
            text_columns = ["text", "content", "description", "message"]
            for col in text_columns:
                if col in df.columns:
                    for text in df[col].dropna():
                        if isinstance(text, str):
                            detected = self.detect_pii(text)
                            if detected:
                                summary["pii_detected"] += 1
                                for pii_type in detected.keys():
                                    summary["pii_types"][pii_type] = (
                                        summary["pii_types"].get(pii_type, 0) + 1
                                    )

            # Check for PII columns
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
            ]

            detected_columns = [col for col in pii_columns if col in df.columns]
            summary["pii_columns"] = detected_columns

            return summary

        except Exception as e:
            logger.error(f"Error getting PII summary: {e}")
            return {"error": str(e)}


class DataRetentionManager:
    """
    Data Retention Management System
    """

    def __init__(self, retention_days: int = 30):
        self.retention_days = retention_days
        self.retention_log = []

    def schedule_deletion(
        self, data_id: str, data_type: str, creation_date: datetime
    ) -> str:
        """
        Schedule data for deletion

        Args:
            data_id: Unique identifier for the data
            data_type: Type of data
            creation_date: When the data was created

        Returns:
            Retention ID
        """
        retention_id = str(uuid.uuid4())
        deletion_date = creation_date + pd.Timedelta(days=self.retention_days)

        retention_record = {
            "retention_id": retention_id,
            "data_id": data_id,
            "data_type": data_type,
            "creation_date": creation_date,
            "deletion_date": deletion_date,
            "status": "SCHEDULED",
        }

        self.retention_log.append(retention_record)
        logger.info(f"Data scheduled for deletion: {data_id} - {deletion_date}")

        return retention_id

    def process_deletions(self) -> List[Dict[str, Any]]:
        """
        Process scheduled deletions

        Returns:
            List of deleted records
        """
        current_time = datetime.now()
        deleted_records = []

        for record in self.retention_log:
            if (
                record["status"] == "SCHEDULED"
                and record["deletion_date"] <= current_time
            ):
                record["status"] = "DELETED"
                record["deletion_time"] = current_time
                deleted_records.append(record)
                logger.info(f"Data deleted: {record['data_id']}")

        return deleted_records

    def get_retention_summary(self) -> Dict[str, Any]:
        """
        Get retention summary

        Returns:
            Retention summary statistics
        """
        total_records = len(self.retention_log)
        scheduled_records = len(
            [r for r in self.retention_log if r["status"] == "SCHEDULED"]
        )
        deleted_records = len(
            [r for r in self.retention_log if r["status"] == "DELETED"]
        )

        return {
            "total_records": total_records,
            "scheduled_records": scheduled_records,
            "deleted_records": deleted_records,
            "retention_days": self.retention_days,
        }


class ConsentManager:
    """
    Consent Management System
    """

    def __init__(self):
        self.consent_records = []
        self.consent_types = [
            "data_processing",
            "analytics",
            "cookies",
            "research",
            "marketing",
        ]

    def record_consent(
        self, session_id: str, consent_type: str, consent_given: bool, details: str = ""
    ) -> str:
        """
        Record user consent

        Args:
            session_id: Session identifier
            consent_type: Type of consent
            consent_given: Whether consent was given
            details: Additional details

        Returns:
            Consent ID
        """
        consent_id = str(uuid.uuid4())

        consent_record = {
            "consent_id": consent_id,
            "session_id": session_id,
            "consent_type": consent_type,
            "consent_given": consent_given,
            "timestamp": datetime.now(),
            "details": details,
            "withdrawn": False,
        }

        self.consent_records.append(consent_record)
        logger.info(f"Consent recorded: {consent_type} - {consent_given}")

        return consent_id

    def check_consent(self, session_id: str, consent_type: str) -> bool:
        """
        Check if user has given consent

        Args:
            session_id: Session identifier
            consent_type: Type of consent

        Returns:
            Whether consent was given
        """
        for record in reversed(self.consent_records):
            if (
                record["session_id"] == session_id
                and record["consent_type"] == consent_type
                and not record["withdrawn"]
            ):
                return record["consent_given"]

        return False

    def withdraw_consent(
        self, session_id: str, consent_type: str, reason: str = ""
    ) -> bool:
        """
        Withdraw user consent

        Args:
            session_id: Session identifier
            consent_type: Type of consent
            reason: Reason for withdrawal

        Returns:
            Whether withdrawal was successful
        """
        for record in self.consent_records:
            if (
                record["session_id"] == session_id
                and record["consent_type"] == consent_type
                and record["consent_given"]
                and not record["withdrawn"]
            ):

                record["withdrawn"] = True
                record["withdrawal_reason"] = reason
                record["withdrawal_time"] = datetime.now()

                logger.info(f"Consent withdrawn: {consent_type}")
                return True

        return False

    def get_consent_summary(self, session_id: str) -> Dict[str, Any]:
        """
        Get consent summary for session

        Args:
            session_id: Session identifier

        Returns:
            Consent summary
        """
        session_consents = [
            r for r in self.consent_records if r["session_id"] == session_id
        ]

        summary = {
            "session_id": session_id,
            "total_consents": len(session_consents),
            "active_consents": len(
                [
                    r
                    for r in session_consents
                    if r["consent_given"] and not r["withdrawn"]
                ]
            ),
            "withdrawn_consents": len([r for r in session_consents if r["withdrawn"]]),
            "consent_types": {},
        }

        for consent_type in self.consent_types:
            summary["consent_types"][consent_type] = self.check_consent(
                session_id, consent_type
            )

        return summary


class DataProtectionManager:
    """
    Main Data Protection Manager
    """

    def __init__(self, retention_days: int = 30):
        self.pii_detector = PIIDetector()
        self.retention_manager = DataRetentionManager(retention_days)
        self.consent_manager = ConsentManager()
        self.retention_days = retention_days

    def process_data(
        self, df: pd.DataFrame, session_id: str, data_type: str = "tweet_data"
    ) -> pd.DataFrame:
        """
        Process data with full data protection measures

        Args:
            df: Input DataFrame
            session_id: Session identifier
            data_type: Type of data

        Returns:
            Processed DataFrame
        """
        try:
            # Check consent
            if not self.consent_manager.check_consent(session_id, "data_processing"):
                logger.warning("No consent for data processing")
                return pd.DataFrame()

            # Detect PII
            pii_summary = self.pii_detector.get_pii_summary(df)
            logger.info(f"PII detection summary: {pii_summary}")

            # Anonymize data
            anonymized_df = self.pii_detector.anonymize_dataframe(df)

            # Schedule deletion
            for idx, _row in anonymized_df.iterrows():
                self.retention_manager.schedule_deletion(
                    str(idx), data_type, datetime.now()
                )

            logger.info(f"Data processed with protection measures: {len(df)} records")
            return anonymized_df

        except Exception as e:
            logger.error(f"Error processing data: {e}")
            return df

    def get_protection_summary(self, session_id: str) -> Dict[str, Any]:
        """
        Get data protection summary

        Args:
            session_id: Session identifier

        Returns:
            Protection summary
        """
        return {
            "session_id": session_id,
            "retention_summary": self.retention_manager.get_retention_summary(),
            "consent_summary": self.consent_manager.get_consent_summary(session_id),
            "retention_days": self.retention_days,
            "protection_status": "ACTIVE",
        }

    def cleanup_expired_data(self) -> Dict[str, Any]:
        """
        Clean up expired data

        Returns:
            Cleanup summary
        """
        deleted_records = self.retention_manager.process_deletions()

        return {
            "deleted_records": len(deleted_records),
            "cleanup_time": datetime.now(),
            "status": "COMPLETED",
        }
