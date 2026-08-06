# resumir.py — Fase 2 del RAG: mandar el texto del PDF a la IA para que lo resuma
import os
from dotenv import load_dotenv
from google import genai

# 1) Cargamos la clave del .env y creamos el cliente
load_dotenv()
cliente = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# 2) Leemos el texto extraído del PDF (Fase 1)
with open("texto_extraido.txt", "r", encoding="utf-8") as archivo:
    texto = archivo.read()

# 3) Armamos la instrucción para la IA
pregunta = f"""Eres un tutor experto en finanzas.
Resume el siguiente material de estudio en español, de forma clara y organizada,
destacando los temas principales que cubre:

{texto[:20000]}
"""

# 4) Llamamos a Gemini y mostramos la respuesta
print("Enviando a la IA... espera unos segundos.\n")
respuesta = cliente.models.generate_content(
    model="gemini-flash-latest",
    contents=pregunta
)
print(respuesta.text)