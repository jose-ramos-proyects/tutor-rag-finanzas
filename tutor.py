# tutor.py — Fase 4 + Modo Experto: RAG con embeddings locales y respaldo de conocimiento general
import os
import numpy as np
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

load_dotenv()
cliente = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# 1) Leer y trocear el libro
with open("texto_extraido.txt", "r", encoding="utf-8") as archivo:
    texto = archivo.read()

tamano = 1500
trozos = [texto[i:i + tamano] for i in range(0, len(texto), tamano)]

# 2) Modelo de embeddings LOCAL (multilingüe)
print("Cargando el modelo de embeddings...")
modelo_emb = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

# 3) Indexar una vez y guardar
ARCHIVO_INDICE = "indice.npy"
if os.path.exists(ARCHIVO_INDICE):
    print("Cargando índice guardado...")
    vectores_trozos = np.load(ARCHIVO_INDICE)
else:
    print(f"Indexando {len(trozos)} trozos localmente...")
    vectores_trozos = modelo_emb.encode(trozos, show_progress_bar=True)
    np.save(ARCHIVO_INDICE, vectores_trozos)
    print("Índice guardado.")

print("¡Listo! Ya puedes preguntarle a tu tutor.\n")

# 4) Bucle de preguntas
while True:
    pregunta = input("Pregunta (o escribe 'salir'): ")
    if pregunta.lower() == "salir":
        break

    v_pregunta = modelo_emb.encode([pregunta])[0]
    similitudes = vectores_trozos @ v_pregunta / (
        np.linalg.norm(vectores_trozos, axis=1) * np.linalg.norm(v_pregunta)
    )
    mejores_idx = np.argsort(similitudes)[-3:][::-1]
    contexto = "\n\n---\n\n".join(trozos[i] for i in mejores_idx)

    # Qué tan relevante fue el mejor trozo del libro (0 a 1)
    mejor_score = similitudes[mejores_idx[0]]
    print(f"\n(relevancia del mejor trozo del libro: {mejor_score:.2f})\n")

    # MODO EXPERTO: usa el libro si cubre; si no, complementa con conocimiento general, etiquetando la fuente
    instruccion = f"""Eres un tutor experto en finanzas. Tienes dos fuentes de información:
1) El CONTEXTO extraído del libro del estudiante (puede estar en inglés).
2) Tu propio conocimiento experto en finanzas.

Reglas para responder (siempre en español, claro y didáctico):
- Si el contexto responde la pregunta, básate en él y empieza esa parte con "📖 Según tu libro:".
- Si el contexto NO cubre la pregunta (o solo en parte), complétala con tu conocimiento general
  y marca esa parte con "🧠 Complemento (conocimiento general):".
- Deja siempre claro qué viene del libro y qué de tu conocimiento propio.

CONTEXTO:
{contexto}

PREGUNTA:
{pregunta}
"""
    respuesta = cliente.models.generate_content(
        model="gemini-flash-latest",
        contents=instruccion,
    )
    print(respuesta.text + "\n")