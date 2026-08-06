# preguntar.py — Fase 3 del RAG: cortar el libro en trozos, buscar los relevantes y preguntar a la IA
import os
from dotenv import load_dotenv
from google import genai

# 1) Cargamos la clave y creamos el cliente
load_dotenv()
cliente = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# 2) Leemos el texto del libro (Fase 1)
with open("texto_extraido.txt", "r", encoding="utf-8") as archivo:
    texto = archivo.read()

# 3) CHUNKING: cortamos el libro en trozos de 1500 caracteres
tamano = 1500
trozos = [texto[i:i + tamano] for i in range(0, len(texto), tamano)]
print(f"El libro se partió en {len(trozos)} trozos.\n")

# 4) La pregunta del usuario
pregunta = input("¿Qué le quieres preguntar a tu libro? ")

# 5) BÚSQUEDA simple: contamos cuántas palabras de la pregunta aparece en cada trozo
palabras = [p.lower() for p in pregunta.split() if len(p) > 3]

def puntaje(trozo):
    t = trozo.lower()
    return sum(t.count(palabra) for palabra in palabras)

# Ordenamos los trozos por relevancia y tomamos los 3 mejores
mejores = sorted(trozos, key=puntaje, reverse=True)[:3]
contexto = "\n\n---\n\n".join(mejores)

# 6) Le pasamos SOLO esos trozos + la pregunta a la IA
instruccion = f"""Eres un tutor experto en finanzas.
Usando ÚNICAMENTE el siguiente contexto extraído de un libro, responde la pregunta
del estudiante de forma clara y didáctica. Si el contexto no contiene la respuesta,
dilo con honestidad en lugar de inventar.

CONTEXTO:
{contexto}

PREGUNTA DEL ESTUDIANTE:
{pregunta}
"""

print("\nBuscando en el libro y pensando la respuesta...\n")
respuesta = cliente.models.generate_content(
    model="gemini-flash-latest",
    contents=instruccion
)
print(respuesta.text)