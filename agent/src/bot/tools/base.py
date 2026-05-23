"""Base configuration and shared utilities for tools."""

import os
import datetime
from loguru import logger
from dotenv import load_dotenv
from openai import OpenAI
import weaviate

load_dotenv()

from config.infisical_loader import get_secrets

secrets = get_secrets()

# Current datetime in New York timezone
Current_datetime_NY = {datetime.datetime.now(datetime.timezone(
    datetime.timedelta(hours=-4))).strftime("%A, %m/%d/%Y")}

# OpenAI client initialization
openai_client = OpenAI(api_key=secrets.get("OPENAI_API_KEY"))

# Constants
PRODUCT_CLASS = "FAQEntry"
OFFER_CLASS = "OfferV1"


def get_config():
    """Get configuration with fallback to defaults."""
    try:
        import config
        return config
    except ImportError:
        logger.warning("Config module not found. Using default configuration.")

        class DefaultConfig:
            AZURE_OPENAI_API_KEY = secrets.get("AZURE_OPENAI_API_KEY")
            AZURE_OPENAI_API_VERSION = secrets.get("AZURE_OPENAI_API_VERSION")
            AZURE_OPENAI_ENDPOINT = secrets.get("AZURE_OPENAI_ENDPOINT")
            LLM_MODEL = secrets.get("AZURE_MODEL")
            BOOKING_API_URL = "http://api:8000/list-rooms"
            API_URL = "http://api:8000"
        return DefaultConfig()


def get_weaviate_client():
    """Get a Weaviate client instance (v4)."""
    try:
        client = weaviate.connect_to_weaviate_cloud(
            cluster_url=secrets.get("WEAVIATE_URL"),
            auth_credentials=weaviate.auth.AuthApiKey(
                secrets.get("WEAVIATE_API_KEY")),
        )
        return client
    except Exception as e:
        logger.error(f"Error creating Weaviate client: {e}")
        return None

def extract_clean_answer(content: str) -> str:
    """Extract only the direct answer, removing any reasoning or meta-commentary."""
    logger.info(f"Starting to clean content: {content}")
    
    try:
        # Fallback: Basic text normalization (since BrainPowa may not be available)
        if content:
            import re
            fallback = content
            
            # Replace common abbreviations
            fallback = re.sub(r'\blbs?\b', 'pounds', fallback, flags=re.IGNORECASE)
            fallback = re.sub(r'\bsqft\b', 'square feet', fallback, flags=re.IGNORECASE)
            fallback = re.sub(r'\$(\d+)', r'\1 dollars', fallback)
            
            # Simplify times: 4:00 PM -> 4 PM, 10:30 AM -> 10:30 AM
            fallback = re.sub(r'(\d{1,2}):00\s*(AM|PM)', r'\1 \2', fallback, flags=re.IGNORECASE)
            
            # Extract first meaningful line
            lines = fallback.split('\n')
            for line in lines:
                line = line.strip()
                if line and not line.startswith(('#', '-', '*')):
                    logger.info(f"Using cleaned response: {line}")
                    return line
        
        return content if content else "I don't have information about that."
        
    except Exception as e:
        logger.error(f"Error cleaning response - {type(e).__name__}: {str(e)}")
        logger.info("Falling back to original content")
        return content if content else "I don't have information about that."