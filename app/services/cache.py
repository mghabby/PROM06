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

logger = logging.getLogger(__name__)

class CacheService:
    """Comprehensive caching service for Twitter data"""
    
    def __init__(self):
        """Initialize cache service"""
        # Initialize session state for since_id tracking
        if "since_ids" not in st.session_state:
            st.session_state.since_ids = {}
        
        if "live_cache" not in st.session_state:
            st.session_state.live_cache = {}
    
    def _build_cache_key(self, keyword: str, language: str, max_tweets: int,
                        start_date: str, end_date: str, country: Optional[str]) -> str:
        """Build canonical cache key matching TwitterService format"""
        return "|".join([
            keyword.strip().lower(),
            language,
            str(int(max_tweets)),
            start_date,
            end_date,
            country or "any",
        ])
    
    @st.cache_data(ttl=900)  # 15 minutes
    def get_cached_results(_self, cache_key: str, raw_records: List[Dict[str, Any]]) -> pd.DataFrame:
        """Cache DataFrame results for 15 minutes"""
        return pd.DataFrame(raw_records)
    
    def store_results(self, keyword: str, df: pd.DataFrame, 
                    language: str = "en", max_tweets: int = 25,
                    start_date: str = None, end_date: str = None,
                    country: Optional[str] = None):
        """Store results in cache"""
        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            logger.info("store_results: nothing to cache (empty or invalid DataFrame).")
            return
            
        cache_key = self._build_cache_key(
            keyword, language, max_tweets, 
            start_date or "", end_date or "", country
        )
        
        try:
            # Store in live cache (JSON format for persistence)
            st.session_state.live_cache[cache_key] = df.to_json(orient="records")
            logger.info(f"Stored results in live cache for key: {cache_key}")
        except Exception as e:
            logger.warning(f"Failed to store results for {cache_key}: {e}")
    
    def get_live_cache(self, keyword: str, language: str = "en", max_tweets: int = 25,
                      start_date: str = None, end_date: str = None,
                      country: Optional[str] = None) -> Optional[pd.DataFrame]:
        """Get cached live results"""
        cache_key = self._build_cache_key(
            keyword, language, max_tweets,
            start_date or "", end_date or "", country
        )
        
        cached_json = st.session_state.live_cache.get(cache_key)
        if cached_json:
            try:
                records = json.loads(cached_json)
                return pd.DataFrame(records)
            except (json.JSONDecodeError, Exception) as e:
                logger.warning(f"Failed to parse cached data: {e}")
                return None
        
        return None
    
    def get_last_live(self, keyword: str, language: str = "en", max_tweets: int = 25,
                      start_date: str = None, end_date: str = None,
                      country: Optional[str] = None) -> Optional[pd.DataFrame]:
        """Get last successful live results (alias for get_live_cache)"""
        return self.get_live_cache(keyword, language, max_tweets, start_date, end_date, country)
    
    def get_since_id(self, keyword: str, language: str = "en", max_tweets: int = 25,
                    start_date: str = None, end_date: str = None,
                    country: Optional[str] = None) -> Optional[str]:
        """Get since_id for incremental fetching"""
        cache_key = self._build_cache_key(
            keyword, language, max_tweets,
            start_date or "", end_date or "", country
        )
        
        return st.session_state.since_ids.get(cache_key)
    
    def update_since_id(self, keyword: str, since_id: str, language: str = "en", 
                       max_tweets: int = 25, start_date: str = None, 
                       end_date: str = None, country: Optional[str] = None):
        """Update since_id for incremental fetching"""
        cache_key = self._build_cache_key(
            keyword, language, max_tweets,
            start_date or "", end_date or "", country
        )
        
        st.session_state.since_ids[cache_key] = since_id
        logger.info(f"Updated since_id for key {cache_key}: {since_id}")
    
    def clear_cache(self):
        """Clear all caches"""
        st.session_state.since_ids = {}
        st.session_state.live_cache = {}
        st.cache_data.clear()
        logger.info("Cleared all caches")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        return {
            "since_id_entries": len(st.session_state.since_ids),
            "live_cache_entries": len(st.session_state.live_cache),
            "cache_keys": list(st.session_state.since_ids.keys())
        }
