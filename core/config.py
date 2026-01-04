# config.py
import os
from dotenv import load_dotenv

# Load environment variables from the .env file
load_dotenv()

# Fetch Pinecone and GroqCloud API keys
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GROQCLOUD_API_KEY = os.getenv("GROQCLOUD_API_KEY")

# You can also validate that the keys are loaded correctly
if not PINECONE_API_KEY or not GROQCLOUD_API_KEY:
    raise ValueError("API keys are missing! Please check your .env file.")
