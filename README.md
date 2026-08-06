# Tutor RAG — Asistente de estudio con IA

Herramienta en Python que lee documentos PDF y responde preguntas sobre su contenido
usando IA (Google Gemini), pensada como un tutor que busca la respuesta en tu propio
material y adapta la explicación al nivel del usuario.

## Cómo funciona

El sistema aplica la técnica **RAG (Retrieval-Augmented Generation)**:
1. Lee el PDF y extrae su texto.
2. Parte el texto en trozos y los convierte en *embeddings* (vectores de significado).
3. Ante una pregunta, busca por **significado** los trozos más relevantes.
4. Le pasa solo esos trozos a la IA, que redacta la respuesta.

Incluye un **modo experto**: si el material no cubre la pregunta, la IA complementa
con conocimiento general, marcando qué viene del libro (📖) y qué de la IA (🧠).

## Estado del proyecto (por fases)
- [x] Fase 1 — Lectura y extracción de texto de PDFs (pypdf)
- [x] Fase 2 — Resumen del contenido vía IA (Google Gemini)
- [x] Fase 3 — Segmentación en trozos (chunking)
- [x] Fase 4 — Búsqueda por significado (embeddings locales con sentence-transformers)
- [x] Modo experto — Complementa con conocimiento general etiquetando la fuente
- [x] Interfaz web con Streamlit
- [ ] Lector universal — soporte para Word y PowerPoint, y varios documentos a la vez
- [ ] Multi-material — indexar todos los cursos en una sola base de conocimiento

## Tecnologías
Python · pypdf · sentence-transformers · google-genai · Streamlit · NumPy · python-dotenv

## Arquitectura (decisión de diseño)
Los *embeddings* corren **localmente** (gratis e ilimitados); solo la generación de la
respuesta usa la API de Gemini. Así se evita el límite del free tier y se optimiza el costo.

Autor: Jose Ramos