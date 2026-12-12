import os

from dotenv import load_dotenv

load_dotenv()  # local dev only; in the container the vars are injected

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "")
PORT = int(os.getenv("PORT", "8000"))

CHAT_MODEL = "claude-haiku-5.5"
EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536
INDEX_DIR = "index/chroma"
CATALOG_PATH = "data/shl_product_catalog.json"
