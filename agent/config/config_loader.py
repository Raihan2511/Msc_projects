import os
from dotenv import load_dotenv

load_dotenv()

def get_secrets():
    """
    Load secrets from environment variables.
    """
    return dict(os.environ)