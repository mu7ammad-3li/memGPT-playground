import os

from dotenv import load_dotenv , find_dotenv

def load_env ():
    _= load_dotenv(find_dotenv())

def get_genai_api_key():
    load_env()
    return os.getenv("GENAI_API_KEY")
