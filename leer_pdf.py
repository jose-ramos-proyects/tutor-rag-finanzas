# leer_pdf.py — Fase 1 del proyecto RAG: leer un PDF y extraer su texto
from pypdf import PdfReader

# 1) Pon aquí el nombre EXACTO de tu PDF (con .pdf al final)
ruta_pdf = "1. 400 IB Questions.pdf"

# 2) Abrimos el PDF
lector = PdfReader(ruta_pdf)

# 3) Recorremos todas las páginas y vamos juntando el texto
texto = ""
for pagina in lector.pages:
    texto += (pagina.extract_text() or "") + "\n"

# 4) Diagnóstico: ¿lo leyó bien?
print(f"Páginas leídas: {len(lector.pages)}")
print(f"Caracteres extraídos: {len(texto)}")
print("----- PRIMEROS 500 CARACTERES -----")
print(texto[:500])
# 5) Guardamos todo el texto extraído en un .txt
with open("texto_extraido.txt", "w", encoding="utf-8") as archivo:
    archivo.write(texto)

print("\n✅ Texto guardado en 'texto_extraido.txt'")