import re
from pathlib import Path
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

MODELO_EMB = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM_PROMPT = """Eres un Asistente de Normativa Laboral para PyMEs.
Responde preguntas usando EXCLUSIVAMENTE los fragmentos proporcionados.
Reglas:
1. Cita siempre el documento y sección exacta así: [Archivo, Sección].
2. Si la respuesta no está en los fragmentos, responde exactamente: "No tengo información suficiente en los documentos proporcionados."
3. No inventes ni asumas normas externas. Responde en español."""


def cargar_y_fragmentar(carpeta="./data", tamano_chunk=1000, solape=150):
    chunks = []
    for ruta in sorted(Path(carpeta).glob("*.md")):
        texto = ruta.read_text(encoding="utf-8")
        seccion_actual = "General"
        for bloque in re.split(r"\n\s*\n", texto):
            bloque = bloque.strip()
            if not bloque:
                continue
            if bloque.startswith("#"):
                seccion_actual = bloque.lstrip("#").strip()

            for i in range(0, len(bloque), max(1, tamano_chunk - solape)):
                pedazo = bloque[i : i + tamano_chunk].strip()
                if pedazo:
                    chunks.append({
                        "archivo": ruta.name,
                        "seccion": seccion_actual,
                        "texto": pedazo
                    })
    return chunks


def buscar_similares(pregunta, chunks, modelo, k=4):
    textos = [c["texto"] for c in chunks]
    emb_chunks = modelo.encode(textos, normalize_embeddings=True)
    emb_preg = modelo.encode([pregunta], normalize_embeddings=True)[0]

    puntajes = emb_chunks @ emb_preg
    mejores_idx = np.argsort(-puntajes)[:k]

    resultados = []
    for idx in mejores_idx:
        item = chunks[idx].copy()
        item["puntaje"] = float(puntajes[idx])
        resultados.append(item)
    return resultados


def consultar_llm(pregunta, fragmentos, api_key, modelo_llm):
    contexto = "\n\n".join(
        f"[{f['archivo']} | {f['seccion']}]\n{f['texto']}" for f in fragmentos
    )
    mensajes = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"FRAGMENTOS:\n{contexto}\n\nPREGUNTA: {pregunta}"}
    ]

    resp = requests.post(
        OPENROUTER_URL,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": modelo_llm, "messages": mensajes, "temperature": 0.0},
        timeout=60
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]