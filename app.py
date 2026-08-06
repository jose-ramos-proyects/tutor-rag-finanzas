# app.py — Fase 5 del RAG: interfaz web con Streamlit
import os
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

load_dotenv()

# Carga pesada UNA sola vez (Streamlit la memoriza con cache_resource)
@st.cache_resource
def cargar_todo():
    cliente = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    modelo_emb = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    with open("texto_extraido.txt", "r", encoding="utf-8") as f:
        texto = f.read()
    tamano = 1500
    trozos = [texto[i:i + tamano] for i in range(0, len(texto), tamano)]
    if os.path.exists("indice.npy"):
        vectores = np.load("indice.npy")
    else:
        vectores = modelo_emb.encode(trozos)
        np.save("indice.npy", vectores)
    return cliente, modelo_emb, trozos, vectores

cliente, modelo_emb, trozos, vectores_trozos = cargar_todo()

# Interfaz
st.title("📚 Mi Tutor de Finanzas")
st.caption("Pregúntale a tu material. Responde con tu libro (📖) y complementa con conocimiento general (🧠).")

pregunta = st.text_input("¿Qué quieres preguntar?")

if st.button("Preguntar") and pregunta:
    with st.spinner("Buscando en tu libro y pensando..."):
        v_pregunta = modelo_emb.encode([pregunta])[0]
        similitudes = vectores_trozos @ v_pregunta / (
            np.linalg.norm(vectores_trozos, axis=1) * np.linalg.norm(v_pregunta)
        )
        mejores_idx = np.argsort(similitudes)[-3:][::-1]
        contexto = "\n\n---\n\n".join(trozos[i] for i in mejores_idx)
        mejor_score = similitudes[mejores_idx[0]]

        instruccion = f"""Eres un tutor experto en finanzas. Tienes dos fuentes:
1) El CONTEXTO extraído del libro del estudiante (puede estar en inglés).
2) Tu propio conocimiento experto en finanzas.

Reglas (responde en español, claro y didáctico):
- Si el contexto responde la pregunta, básate en él y empieza con "📖 Según tu libro:".
- Si no lo cubre (o solo en parte), complementa con tu conocimiento y márcalo con "🧠 Complemento (conocimiento general):".
- Deja claro qué viene de cada fuente.

CONTEXTO:
{contexto}

PREGUNTA:
{pregunta}
"""
        respuesta = cliente.models.generate_content(
            model="gemini-flash-latest",
            contents=instruccion,
        )

    st.metric("Relevancia del mejor trozo del libro", f"{mejor_score:.2f}")
    st.markdown(respuesta.text)