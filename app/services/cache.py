"""
Caching Service
Results cache + since_id + live cache + force refresh
"""

import streamlit as st
import json
import pandas as pd
import logging
from typing import Optional, Dict, Any, List
from datetime import datetime
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class QueryKey:
    term: str
    lang: str
    country: str
    start_date: str
    end_date: str
    count: int
    demo: bool
    force_refresh: bool

def make_cache_key(
    term: str,
    lang: str,
    country: str,
    start_date: str,
    end_date: str,
    count: int,
    demo: bool,
    force_refresh: bool,
) -> str:
    """Build comprehensive cache key with demo/live separation"""
    # Separate namespaces for demo vs live to guarantee isolation
    ns = "demo" if demo else "live"
    return (
        f"{ns}|t={term}|l={lang}|c={country}|"
        f"from={start_date}|to={end_date}|n={count}|force={int(force_refresh)}"
    )

class CacheService:
    """Comprehensive caching service for Twitter data"""
    
    def __init__(self):
        """Initialize cache service"""
        # Initialize session state for cache storage
        if "cache_store" not in st.session_state:
            st.session_state.cache_store = {}
        
        if "since_ids" not in st.session_state:
            st.session_state.since_ids = {}
    
    def store_results(self, keyword: str, df: pd.DataFrame, 
                    language: str = "en", max_tweets: int = 25,
                    start_date: str = None, end_date: str = None,
                    country: Optional[str] = None, demo: bool = False,
                    force_refresh: bool = False):
        """Store results in cache with comprehensive key"""
        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            logger.info("store_results: nothing to cache (empty or invalid DataFrame).")
            return
            
        cache_key = make_cache_key(
            keyword.strip().lower(), language, country or "any",
            start_date or "", end_date or "", max_tweets, demo, force_refresh
        )
        
        try:
            # Store in cache (JSON format for persistence)
            st.session_state.cache_store[cache_key] = df.to_json(orient="records")
            logger.info(f"Stored results in cache for key: {cache_key}")
        except Exception as e:
            logger.warning(f"Failed to store results for {cache_key}: {e}")
    
    def get_cached_results(self, keyword: str, language: str = "en", max_tweets: int = 25,
                          start_date: str = None, end_date: str = None,
                          country: Optional[str] = None, demo: bool = False,
                          force_refresh: bool = False) -> Optional[pd.DataFrame]:
        """Get cached results with comprehensive key"""
        cache_key = make_cache_key(
            keyword.strip().lower(), language, country or "any",
            start_date or "", end_date or "", max_tweets, demo, force_refresh
        )
        
        cached_json = st.session_state.cache_store.get(cache_key)
        if cached_json:
            try:
                records = json.loads(cached_json)
                return pd.DataFrame(records)
            except (json.JSONDecodeError, Exception) as e:
                logger.warning(f"Failed to parse cached data: {e}")
                return None
        
        return None
    
    def get_since_id(self, keyword: str, language: str = "en", max_tweets: int = 25,
                    start_date: str = None, end_date: str = None,
                    country: Optional[str] = None) -> Optional[str]:
        """Get since_id for incremental fetching"""
        cache_key = make_cache_key(
            keyword.strip().lower(), language, country or "any",
            start_date or "", end_date or "", max_tweets, False, False
        )
        
        return st.session_state.since_ids.get(cache_key)
    
    def update_since_id(self, keyword: str, since_id: str, language: str = "en", 
                       max_tweets: int = 25, start_date: str = None, 
                       end_date: str = None, country: Optional[str] = None):
        """Update since_id for incremental fetching"""
        cache_key = make_cache_key(
            keyword.strip().lower(), language, country or "any",
            start_date or "", end_date or "", max_tweets, False, False
        )
        
        st.session_state.since_ids[cache_key] = since_id
        logger.info(f"Updated since_id for key {cache_key}: {since_id}")
    
    def clear_cache(self):
        """Clear all caches"""
        st.session_state.since_ids = {}
        st.session_state.cache_store = {}
        st.cache_data.clear()
        logger.info("Cleared all caches")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        return {
            "since_id_entries": len(st.session_state.since_ids),
            "cache_entries": len(st.session_state.cache_store),
            "cache_keys": list(st.session_state.cache_store.keys())
        }
