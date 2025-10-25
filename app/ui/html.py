"""
HTML Rendering Utilities
Centralized HTML rendering with proper dedenting
"""

from textwrap import dedent
import streamlit as st


def render_html(html: str) -> None:
    """Dedent + render HTML safely"""
    st.markdown(dedent(html.lstrip("\n")), unsafe_allow_html=True)
