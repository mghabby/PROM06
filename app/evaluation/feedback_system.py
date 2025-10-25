"""
Feedback System for User Experience Evaluation and Data Collection
"""

import json
import logging
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from config.settings import get_config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeedbackSystem:
    """
    Feedback System for collecting and managing user feedback
    """

    def __init__(self):
        self.config = get_config()
        self.db_path = self.config["database"]["sqlite_path"]
        self._init_database()

    def _init_database(self):
        """Initialize feedback database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Create feedback table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS user_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    feedback_type TEXT NOT NULL,
                    sus_score INTEGER,
                    sus_responses TEXT,
                    qualitative_feedback TEXT,
                    consent_given BOOLEAN DEFAULT FALSE,
                    consent_timestamp TIMESTAMP,
                    user_agent TEXT,
                    ip_address TEXT,
                    additional_data TEXT
                )
            """
            )

            # Create SUS responses table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS sus_responses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    feedback_id INTEGER,
                    question_number INTEGER NOT NULL,
                    response INTEGER NOT NULL,
                    question_text TEXT NOT NULL,
                    FOREIGN KEY (feedback_id) REFERENCES user_feedback (id)
                )
            """
            )

            # Create qualitative feedback table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS qualitative_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    feedback_id INTEGER,
                    category TEXT NOT NULL,
                    feedback_text TEXT NOT NULL,
                    sentiment_score REAL,
                    keywords TEXT,
                    FOREIGN KEY (feedback_id) REFERENCES user_feedback (id)
                )
            """
            )

            conn.commit()
            conn.close()
            logger.info("Feedback database initialized successfully")

        except Exception as e:
            logger.error(f"Error initializing feedback database: {e}")

    def get_session_id(self) -> str:
        """Get or create session ID for tracking"""
        if "feedback_session_id" not in st.session_state:
            st.session_state.feedback_session_id = (
                f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
        return st.session_state.feedback_session_id

    def store_sus_feedback(self, sus_responses: List[int], consent_given: bool) -> int:
        """Store SUS feedback in database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Calculate SUS score
            sus_score = self._calculate_sus_score(sus_responses)

            # Store main feedback record
            cursor.execute(
                """
                INSERT INTO user_feedback
                (session_id, feedback_type, sus_score, sus_responses, consent_given, consent_timestamp)
                VALUES (?, ?, ?, ?, ?, ?)
            """,
                (
                    self.get_session_id(),
                    "SUS",
                    sus_score,
                    json.dumps(sus_responses),
                    consent_given,
                    datetime.now() if consent_given else None,
                ),
            )

            feedback_id = cursor.lastrowid

            # Store individual SUS responses
            sus_questions = self._get_sus_questions()
            for i, response in enumerate(sus_responses):
                cursor.execute(
                    """
                    INSERT INTO sus_responses
                    (feedback_id, question_number, response, question_text)
                    VALUES (?, ?, ?, ?)
                """,
                    (feedback_id, i + 1, response, sus_questions[i]),
                )

            conn.commit()
            conn.close()

            logger.info(
                f"SUS feedback stored successfully: ID {feedback_id}, Score {sus_score}"
            )
            return feedback_id

        except Exception as e:
            logger.error(f"Error storing SUS feedback: {e}")
            return -1

    def store_qualitative_feedback(
        self, feedback_text: str, category: str, consent_given: bool
    ) -> int:
        """Store qualitative feedback in database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Analyze feedback sentiment
            sentiment_score = self._analyze_sentiment(feedback_text)
            keywords = self._extract_keywords(feedback_text)

            # Store main feedback record
            cursor.execute(
                """
                INSERT INTO user_feedback
                (session_id, feedback_type, qualitative_feedback, consent_given, consent_timestamp)
                VALUES (?, ?, ?, ?, ?)
            """,
                (
                    self.get_session_id(),
                    "QUALITATIVE",
                    feedback_text,
                    consent_given,
                    datetime.now() if consent_given else None,
                ),
            )

            feedback_id = cursor.lastrowid

            # Store qualitative feedback details
            cursor.execute(
                """
                INSERT INTO qualitative_feedback
                (feedback_id, category, feedback_text, sentiment_score, keywords)
                VALUES (?, ?, ?, ?, ?)
            """,
                (
                    feedback_id,
                    category,
                    feedback_text,
                    sentiment_score,
                    json.dumps(keywords),
                ),
            )

            conn.commit()
            conn.close()

            logger.info(f"Qualitative feedback stored successfully: ID {feedback_id}")
            return feedback_id

        except Exception as e:
            logger.error(f"Error storing qualitative feedback: {e}")
            return -1

    def _calculate_sus_score(self, responses: List[int]) -> int:
        """Calculate SUS score from responses"""
        if len(responses) != 10:
            return 0

        # SUS scoring: odd questions (1,3,5,7,9) subtract 1, even questions (2,4,6,8,10) subtract from 5
        score = 0
        for i, response in enumerate(responses):
            if (i + 1) % 2 == 1:  # Odd questions
                score += response - 1
            else:  # Even questions
                score += 5 - response

        # Convert to 0-100 scale
        return score * 2.5

    def _get_sus_questions(self) -> List[str]:
        """Get SUS questions"""
        return [
            "I think that I would like to use this system frequently",
            "I found the system unnecessarily complex",
            "I thought the system was easy to use",
            "I think that I would need the support of a technical person to be able to use this system",
            "I found the various functions in this system were well integrated",
            "I thought there was too much inconsistency in this system",
            "I would imagine that most people would learn to use this system very quickly",
            "I found the system very cumbersome to use",
            "I felt very confident using the system",
            "I needed to learn a lot of things before I could get going with this system",
        ]

    def _analyze_sentiment(self, text: str) -> float:
        """Analyze sentiment of feedback text"""
        # Simple sentiment analysis based on keywords
        positive_words = [
            "good",
            "great",
            "excellent",
            "amazing",
            "wonderful",
            "fantastic",
            "love",
            "like",
            "helpful",
            "useful",
        ]
        negative_words = [
            "bad",
            "terrible",
            "awful",
            "hate",
            "dislike",
            "confusing",
            "difficult",
            "hard",
            "poor",
            "useless",
        ]

        text_lower = text.lower()
        positive_count = sum(1 for word in positive_words if word in text_lower)
        negative_count = sum(1 for word in negative_words if word in text_lower)

        if positive_count + negative_count == 0:
            return 0.0

        return (positive_count - negative_count) / (positive_count + negative_count)

    def _extract_keywords(self, text: str) -> List[str]:
        """Extract keywords from feedback text"""
        # Simple keyword extraction
        keywords = []
        words = text.lower().split()

        # Common feedback keywords
        feedback_keywords = [
            "interface",
            "design",
            "usability",
            "functionality",
            "performance",
            "speed",
            "accuracy",
            "bias",
            "fairness",
            "transparency",
            "privacy",
            "security",
            "dashboard",
            "visualization",
            "charts",
            "maps",
            "tweets",
            "sentiment",
            "emotion",
            "analysis",
            "explanation",
            "lime",
            "shap",
            "model",
        ]

        for word in words:
            if word in feedback_keywords:
                keywords.append(word)

        return list(set(keywords))  # Remove duplicates

    def get_feedback_summary(self) -> Dict[str, Any]:
        """Get feedback summary statistics"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Get total feedback count
            cursor.execute("SELECT COUNT(*) FROM user_feedback")
            total_feedback = cursor.fetchone()[0]

            # Get SUS feedback count and average score
            cursor.execute(
                'SELECT COUNT(*), AVG(sus_score) FROM user_feedback WHERE feedback_type = "SUS"'
            )
            sus_result = cursor.fetchone()
            sus_count = sus_result[0] if sus_result[0] else 0
            sus_avg = sus_result[1] if sus_result[1] else 0

            # Get qualitative feedback count
            cursor.execute(
                'SELECT COUNT(*) FROM user_feedback WHERE feedback_type = "QUALITATIVE"'
            )
            qualitative_count = cursor.fetchone()[0]

            # Get consent statistics
            cursor.execute(
                "SELECT COUNT(*) FROM user_feedback WHERE consent_given = TRUE"
            )
            consent_count = cursor.fetchone()[0]

            # Get recent feedback (last 30 days)
            cursor.execute(
                """
                SELECT COUNT(*) FROM user_feedback
                WHERE timestamp >= datetime('now', '-30 days')
            """
            )
            recent_feedback = cursor.fetchone()[0]

            conn.close()

            return {
                "total_feedback": total_feedback,
                "sus_count": sus_count,
                "sus_average_score": round(sus_avg, 2) if sus_avg else 0,
                "qualitative_count": qualitative_count,
                "consent_count": consent_count,
                "recent_feedback": recent_feedback,
                "consent_rate": (
                    round((consent_count / total_feedback * 100), 2)
                    if total_feedback > 0
                    else 0
                ),
            }

        except Exception as e:
            logger.error(f"Error getting feedback summary: {e}")
            return {}

    def get_sus_analysis(self) -> Dict[str, Any]:
        """Get SUS analysis and insights"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Get SUS responses
            cursor.execute(
                """
                SELECT sr.question_number, sr.question_text, AVG(sr.response) as avg_response
                FROM sus_responses sr
                JOIN user_feedback uf ON sr.feedback_id = uf.id
                WHERE uf.consent_given = TRUE
                GROUP BY sr.question_number, sr.question_text
                ORDER BY sr.question_number
            """
            )

            sus_results = cursor.fetchall()

            # Get SUS score distribution
            cursor.execute(
                """
                SELECT sus_score, COUNT(*) as count
                FROM user_feedback
                WHERE feedback_type = "SUS" AND consent_given = TRUE
                GROUP BY sus_score
                ORDER BY sus_score
            """
            )

            score_distribution = cursor.fetchall()

            conn.close()

            return {
                "question_analysis": sus_results,
                "score_distribution": score_distribution,
                "total_responses": len(sus_results),
            }

        except Exception as e:
            logger.error(f"Error getting SUS analysis: {e}")
            return {}

    def get_qualitative_analysis(self) -> Dict[str, Any]:
        """Get qualitative feedback analysis"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Get qualitative feedback by category
            cursor.execute(
                """
                SELECT qf.category, COUNT(*) as count, AVG(qf.sentiment_score) as avg_sentiment
                FROM qualitative_feedback qf
                JOIN user_feedback uf ON qf.feedback_id = uf.id
                WHERE uf.consent_given = TRUE
                GROUP BY qf.category
                ORDER BY count DESC
            """
            )

            category_analysis = cursor.fetchall()

            # Get most common keywords
            cursor.execute(
                """
                SELECT qf.keywords
                FROM qualitative_feedback qf
                JOIN user_feedback uf ON qf.feedback_id = uf.id
                WHERE uf.consent_given = TRUE AND qf.keywords IS NOT NULL
            """
            )

            keyword_results = cursor.fetchall()

            # Count keywords
            keyword_counts = {}
            for result in keyword_results:
                keywords = json.loads(result[0])
                for keyword in keywords:
                    keyword_counts[keyword] = keyword_counts.get(keyword, 0) + 1

            # Get top keywords
            top_keywords = sorted(
                keyword_counts.items(), key=lambda x: x[1], reverse=True
            )[:10]

            conn.close()

            return {
                "category_analysis": category_analysis,
                "top_keywords": top_keywords,
                "total_feedback": len(category_analysis),
            }

        except Exception as e:
            logger.error(f"Error getting qualitative analysis: {e}")
            return {}


def create_feedback_interface():
    """Create feedback interface for Streamlit"""

    st.header("📝 User Feedback & Evaluation")

    # Initialize feedback system
    if "feedback_system" not in st.session_state:
        st.session_state.feedback_system = FeedbackSystem()

    feedback_system = st.session_state.feedback_system

    # Create tabs for different feedback aspects
    tabs = st.tabs(
        [
            "📊 SUS Usability Scale",
            "💬 Qualitative Feedback",
            "📈 Feedback Analysis",
            "📋 Feedback Summary",
        ]
    )

    with tabs[0]:
        create_sus_tab(feedback_system)

    with tabs[1]:
        create_qualitative_tab(feedback_system)

    with tabs[2]:
        create_analysis_tab(feedback_system)

    with tabs[3]:
        create_summary_tab(feedback_system)


def create_sus_tab(feedback_system):
    """Create SUS usability scale tab"""

    st.subheader("📊 System Usability Scale (SUS)")

    st.markdown(
        """
    **About SUS:**
    The System Usability Scale (SUS) is a reliable tool for measuring usability.
    It consists of 10 statements with responses on a 5-point scale from "Strongly Disagree" to "Strongly Agree".

    **Scoring:**
    - Scores range from 0 to 100
    - Scores above 80 are considered excellent
    - Scores between 70-80 are good
    - Scores between 50-70 are acceptable
    - Scores below 50 are poor
    """
    )

    # Get SUS questions
    sus_questions = feedback_system._get_sus_questions()

    # Create SUS form
    with st.form("sus_form"):
        st.markdown("### Please rate your agreement with each statement:")

        sus_responses = []

        for i, question in enumerate(sus_questions):
            col1, col2 = st.columns([3, 1])

            with col1:
                st.write(f"**{i+1}.** {question}")

            with col2:
                response = st.selectbox(
                    "Response",
                    [1, 2, 3, 4, 5],
                    format_func=lambda x: [
                        "Strongly Disagree",
                        "Disagree",
                        "Neutral",
                        "Agree",
                        "Strongly Agree",
                    ][x - 1],
                    key=f"sus_{i}",
                )
                sus_responses.append(response)

        # Consent checkbox
        st.markdown("### Consent")
        consent_given = st.checkbox(
            "I consent to my feedback being used for research and system improvement purposes",
            key="sus_consent",
        )

        # Submit button
        submitted = st.form_submit_button("Submit SUS Feedback", type="primary")

        if submitted:
            if len(sus_responses) == 10:
                # Calculate SUS score
                sus_score = feedback_system._calculate_sus_score(sus_responses)

                # Store feedback
                feedback_id = feedback_system.store_sus_feedback(
                    sus_responses, consent_given
                )

                if feedback_id > 0:
                    st.success("✅ SUS feedback submitted successfully!")

                    # Display score
                    st.markdown("### Your SUS Score")
                    st.metric("SUS Score", f"{sus_score:.1f}")

                    # Score interpretation
                    if sus_score >= 80:
                        st.success("🎉 Excellent usability!")
                    elif sus_score >= 70:
                        st.success("👍 Good usability!")
                    elif sus_score >= 50:
                        st.warning("⚠️ Acceptable usability")
                    else:
                        st.error("❌ Poor usability")

                    # Consent status
                    if consent_given:
                        st.info(
                            "✅ Consent given - your feedback will be used for research"
                        )
                    else:
                        st.warning(
                            "⚠️ No consent given - your feedback will not be stored"
                        )
                else:
                    st.error("❌ Failed to submit feedback. Please try again.")
            else:
                st.error("❌ Please answer all 10 questions.")


def create_qualitative_tab(feedback_system):
    """Create qualitative feedback tab"""

    st.subheader("💬 Qualitative Feedback")

    st.markdown(
        """
    **Share your thoughts:**
    Please provide detailed feedback about your experience with the dashboard.
    Your insights help us improve the system and understand user needs.
    """
    )

    # Create qualitative feedback form
    with st.form("qualitative_form"):
        st.markdown("### Feedback Categories")

        # Feedback category
        category = st.selectbox(
            "Feedback Category",
            [
                "General Experience",
                "Usability & Interface",
                "Functionality & Features",
                "Performance & Speed",
                "Accuracy & Reliability",
                "Bias & Fairness",
                "Transparency & Explainability",
                "Privacy & Security",
                "Visualizations & Charts",
                "Data Quality",
                "Other",
            ],
            key="feedback_category",
        )

        # Feedback text
        feedback_text = st.text_area(
            "Your Feedback",
            placeholder="Please share your thoughts, suggestions, or concerns about the dashboard...",
            height=150,
            key="feedback_text",
        )

        # Consent checkbox
        st.markdown("### Consent")
        consent_given = st.checkbox(
            "I consent to my feedback being used for research and system improvement purposes",
            key="qualitative_consent",
        )

        # Submit button
        submitted = st.form_submit_button("Submit Feedback", type="primary")

        if submitted:
            if feedback_text.strip():
                # Store feedback
                feedback_id = feedback_system.store_qualitative_feedback(
                    feedback_text, category, consent_given
                )

                if feedback_id > 0:
                    st.success("✅ Feedback submitted successfully!")

                    # Analyze sentiment
                    sentiment_score = feedback_system._analyze_sentiment(feedback_text)

                    # Display sentiment
                    if sentiment_score > 0.2:
                        st.success("😊 Positive feedback detected")
                    elif sentiment_score < -0.2:
                        st.warning("😟 Negative feedback detected")
                    else:
                        st.info("😐 Neutral feedback detected")

                    # Consent status
                    if consent_given:
                        st.info(
                            "✅ Consent given - your feedback will be used for research"
                        )
                    else:
                        st.warning(
                            "⚠️ No consent given - your feedback will not be stored"
                        )
                else:
                    st.error("❌ Failed to submit feedback. Please try again.")
            else:
                st.error("❌ Please provide feedback text.")


def create_analysis_tab(feedback_system):
    """Create feedback analysis tab"""

    st.subheader("📈 Feedback Analysis")

    # Get analysis data
    sus_analysis = feedback_system.get_sus_analysis()
    qualitative_analysis = feedback_system.get_qualitative_analysis()

    if sus_analysis and sus_analysis["total_responses"] > 0:
        st.markdown("### SUS Analysis")

        # Question analysis
        st.markdown("#### Question-by-Question Analysis")

        question_data = []
        for question_num, question_text, avg_response in sus_analysis[
            "question_analysis"
        ]:
            question_data.append(
                {
                    "Question": f"{question_num}. {question_text}",
                    "Average Response": f"{avg_response:.2f}",
                    "Interpretation": (
                        "Positive"
                        if avg_response >= 3.5
                        else "Negative" if avg_response <= 2.5 else "Neutral"
                    ),
                }
            )

        if question_data:
            df_questions = pd.DataFrame(question_data)
            st.dataframe(df_questions, use_container_width=True)

        # Score distribution
        st.markdown("#### SUS Score Distribution")

        if sus_analysis["score_distribution"]:
            score_data = []
            for score, count in sus_analysis["score_distribution"]:
                score_data.append(
                    {
                        "Score Range": f"{score:.0f}-{score+2.4:.0f}",
                        "Count": count,
                        "Percentage": f"{(count/sum(c for _, c in sus_analysis['score_distribution'])*100):.1f}%",
                    }
                )

            df_scores = pd.DataFrame(score_data)
            st.dataframe(df_scores, use_container_width=True)

    if qualitative_analysis and qualitative_analysis["total_feedback"] > 0:
        st.markdown("### Qualitative Analysis")

        # Category analysis
        st.markdown("#### Feedback by Category")

        category_data = []
        for category, count, avg_sentiment in qualitative_analysis["category_analysis"]:
            category_data.append(
                {
                    "Category": category,
                    "Count": count,
                    "Average Sentiment": f"{avg_sentiment:.2f}",
                    "Sentiment": (
                        "Positive"
                        if avg_sentiment > 0.2
                        else "Negative" if avg_sentiment < -0.2 else "Neutral"
                    ),
                }
            )

        if category_data:
            df_categories = pd.DataFrame(category_data)
            st.dataframe(df_categories, use_container_width=True)

        # Top keywords
        st.markdown("#### Most Common Keywords")

        if qualitative_analysis["top_keywords"]:
            keyword_data = []
            for keyword, count in qualitative_analysis["top_keywords"]:
                keyword_data.append({"Keyword": keyword, "Count": count})

            df_keywords = pd.DataFrame(keyword_data)
            st.dataframe(df_keywords, use_container_width=True)

    if not sus_analysis or sus_analysis["total_responses"] == 0:
        st.info("No SUS feedback data available for analysis.")

    if not qualitative_analysis or qualitative_analysis["total_feedback"] == 0:
        st.info("No qualitative feedback data available for analysis.")


def create_summary_tab(feedback_system):
    """Create feedback summary tab"""

    st.subheader("📋 Feedback Summary")

    # Get feedback summary
    summary = feedback_system.get_feedback_summary()

    if summary:
        st.markdown("### Overall Statistics")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Feedback", summary["total_feedback"])

        with col2:
            st.metric("SUS Responses", summary["sus_count"])

        with col3:
            st.metric("Qualitative Feedback", summary["qualitative_count"])

        with col4:
            st.metric("Consent Rate", f"{summary['consent_rate']:.1f}%")

        # SUS Score
        if summary["sus_count"] > 0:
            st.markdown("### SUS Score Analysis")

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Average SUS Score", f"{summary['sus_average_score']:.1f}")

            with col2:
                if summary["sus_average_score"] >= 80:
                    st.success("🎉 Excellent usability!")
                elif summary["sus_average_score"] >= 70:
                    st.success("👍 Good usability!")
                elif summary["sus_average_score"] >= 50:
                    st.warning("⚠️ Acceptable usability")
                else:
                    st.error("❌ Poor usability")

        # Recent Activity
        st.markdown("### Recent Activity")
        st.metric("Feedback (Last 30 Days)", summary["recent_feedback"])

        # Consent Statistics
        st.markdown("### Consent Statistics")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Consent Given", summary["consent_count"])

        with col2:
            st.metric("Consent Rate", f"{summary['consent_rate']:.1f}%")

        # Data Export
        st.markdown("### Data Export")

        if st.button("Export Feedback Data"):
            try:
                conn = sqlite3.connect(feedback_system.db_path)

                # Export SUS data
                sus_df = pd.read_sql_query(
                    """
                    SELECT uf.id, uf.session_id, uf.timestamp, uf.sus_score, uf.consent_given,
                           sr.question_number, sr.response, sr.question_text
                    FROM user_feedback uf
                    LEFT JOIN sus_responses sr ON uf.id = sr.feedback_id
                    WHERE uf.feedback_type = "SUS" AND uf.consent_given = TRUE
                    ORDER BY uf.timestamp DESC
                """,
                    conn,
                )

                # Export qualitative data
                qualitative_df = pd.read_sql_query(
                    """
                    SELECT uf.id, uf.session_id, uf.timestamp, uf.qualitative_feedback, uf.consent_given,
                           qf.category, qf.sentiment_score, qf.keywords
                    FROM user_feedback uf
                    LEFT JOIN qualitative_feedback qf ON uf.id = qf.feedback_id
                    WHERE uf.feedback_type = "QUALITATIVE" AND uf.consent_given = TRUE
                    ORDER BY uf.timestamp DESC
                """,
                    conn,
                )

                conn.close()

                # Create Excel file
                with pd.ExcelWriter("feedback_data.xlsx", engine="openpyxl") as writer:
                    sus_df.to_excel(writer, sheet_name="SUS_Responses", index=False)
                    qualitative_df.to_excel(
                        writer, sheet_name="Qualitative_Feedback", index=False
                    )

                st.success("✅ Feedback data exported successfully!")
                st.download_button(
                    label="Download Feedback Data",
                    data=open("feedback_data.xlsx", "rb").read(),
                    file_name=f"feedback_data_{datetime.now().strftime('%Y%m%d')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )

            except Exception as e:
                st.error(f"❌ Error exporting data: {e}")

    else:
        st.info("No feedback data available.")
