import os
from dotenv import load_dotenv

load_dotenv()

class config:
    MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/agentic")
    SECRET_KEY = os.getenv("SECRET_KEY", "fallback")