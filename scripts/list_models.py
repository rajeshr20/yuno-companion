"""List Gemini models that your API key can use for chat (generateContent)."""
import os

from dotenv import load_dotenv
from google import genai

load_dotenv()  # reads GEMINI_API_KEY from the .env file

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

for model in client.models.list():
    # Only show models that can generate text replies
    if "generateContent" in (model.supported_actions or []):
        print(model.name)
