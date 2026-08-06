# listar_modelos.py — ver qué modelos admite MI clave
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
cliente = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

print("Modelos disponibles para tu clave:\n")
for m in cliente.models.list():
    print(m.name)