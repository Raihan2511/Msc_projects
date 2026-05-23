import os
from dotenv import load_dotenv

load_dotenv()

class SecretsDict:
    """
    A dictionary-like wrapper that reads from environment variables.
    This replaces Infisical and reads directly from .env file.
    """
    def get(self, key: str, default=None):
        """Get value from environment variable."""
        return os.getenv(key, default)
    
    def __getitem__(self, key: str):
        """Allow dict-like access."""
        value = os.getenv(key)
        if value is None:
            raise KeyError(f"Environment variable '{key}' not found")
        return value

def get_secrets():
    """
    Return a dictionary-like object that reads from environment variables.
    This replaces Infisical and reads directly from .env file.
    """
    return SecretsDict()