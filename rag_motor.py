import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import requests
from sentence_transformers import SentenceTransformer

MODELO_EMB = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MENSAJE_ABSTENCION = "No tengo información suficiente en los documentos proporcionados."

SYSTEM_PROMPT = f"""Eres un Asistente de Normativa Laboral para PyMEs.
Responde preguntas usando EXCLUSIVAMENTE los fragmentos proporcionados.
Reglas:
1. Cita siempre el documento y sección exacta así: [Archivo, Sección].
2. Si la respuesta no está en los fragmentos, responde exactamente: "{MENSAJE_ABSTENCION}"
3. No inventes ni asumas normas externas. Responde en español."""

# Prompt de la línea base (LLM sin recuperación) usado para comparar contra RAG.
SYSTEM_PROMPT_SIN_RAG = """Eres un Asistente de Normativa Laboral para PyMEs en Colombia.
Responde la pregunta de forma breve y en español, indicando la norma en la que te basas."""


def _partir_en_chunks(texto, tamano_chunk, solape):
    """Divide un texto en trozos de hasta `tamano_chunk` caracteres sin cortar palabras,
    repitiendo aproximadamente `solape` caracteres entre trozos consecutivos."""
    palabras = texto.split()
    chunks, actual = [], []
    for palabra in palabras:
        if actual and len(" ".join(actual + [palabra])) > tamano_chunk:
            chunks.append(" ".join(actual))
            # Conservar las últimas palabras como solape para el siguiente trozo
            cola, largo = [], 0
            for p in reversed(actual):
                if largo + len(p) + 1 > solape:
                    break
                cola.insert(0, p)
                largo += len(p) + 1
            actual = cola
        actual.append(palabra)
    if actual:
        chunks.append(" ".join(actual))
    return chunks


def cargar_y_fragmentar(carpeta="./data", tamano_chunk=1500, solape=150):
    """Lee los .md de `carpeta` y los fragmenta por sección (encabezados '## ').

    Cada fragmento guarda como metadatos el archivo, el título del documento y la
    sección (solo la línea del encabezado). El título y la línea de 'Fuente' del
    documento no generan fragmentos propios, para no ocupar posiciones del top-k.
    """
    chunks = []
    for ruta in sorted(Path(carpeta).glob("*.md")):
        titulo, seccion, lineas = ruta.stem, None, []
        secciones = []
        for linea in ruta.read_text(encoding="utf-8").splitlines():
            if linea.startswith("## "):
                if seccion and lineas:
                    secciones.append((seccion, lineas))
                seccion, lineas = linea[3:].strip(), []
            elif linea.startswith("# "):
                titulo = linea[2:].strip()
            elif seccion and linea.strip():
                lineas.append(linea.strip())
        if seccion and lineas:
            secciones.append((seccion, lineas))

        for seccion, lineas in secciones:
            for pedazo in _partir_en_chunks("\n".join(lineas), tamano_chunk, solape):
                chunks.append({
                    "archivo": ruta.name,
                    "titulo": titulo,
                    "seccion": seccion,
                    "texto": pedazo,
                })
    return chunks


@lru_cache(maxsize=32)
def _embeddings_corpus(modelo, textos):
    return modelo.encode(list(textos), normalize_embeddings=True)


def buscar_similares(pregunta, chunks, modelo, k=4):
    """Recupera los k fragmentos más similares a la pregunta (similitud coseno).

    Se embebe el texto junto con su sección para que el encabezado del artículo
    también aporte a la búsqueda. Los embeddings del corpus se guardan en caché.
    """
    textos = tuple(f"{c['seccion']}\n{c['texto']}" for c in chunks)
    emb_chunks = _embeddings_corpus(modelo, textos)
    emb_preg = modelo.encode([pregunta], normalize_embeddings=True)[0]

    puntajes = emb_chunks @ emb_preg
    mejores_idx = np.argsort(-puntajes)[:k]

    resultados = []
    for idx in mejores_idx:
        item = chunks[idx].copy()
        item["puntaje"] = float(puntajes[idx])
        resultados.append(item)
    return resultados


def _llamar_openrouter(mensajes, api_key, modelo_llm, temperatura=0.0):
    resp = requests.post(
        OPENROUTER_URL,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": modelo_llm, "messages": mensajes, "temperature": temperatura},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def consultar_llm(pregunta, fragmentos, api_key, modelo_llm):
    """Genera la respuesta RAG a partir de los fragmentos recuperados."""
    contexto = "\n\n".join(
        f"[{f['archivo']}, {f['seccion']}]\n{f['texto']}" for f in fragmentos
    )
    mensajes = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"FRAGMENTOS:\n{contexto}\n\nPREGUNTA: {pregunta}"},
    ]
    return _llamar_openrouter(mensajes, api_key, modelo_llm)


def consultar_llm_sin_rag(pregunta, api_key, modelo_llm):
    """Línea base: el mismo LLM responde sin documentos (para medir alucinaciones)."""
    mensajes = [
        {"role": "system", "content": SYSTEM_PROMPT_SIN_RAG},
        {"role": "user", "content": pregunta},
    ]
    return _llamar_openrouter(mensajes, api_key, modelo_llm)


def es_abstencion(respuesta):
    """True si el asistente se abstuvo por completo (la respuesta es el mensaje de abstención).
    Una respuesta parcial que solo aclara que le falta una parte no cuenta como abstención."""
    texto = respuesta.strip().lower().replace("ó", "o")
    return texto.startswith("no tengo informacion suficiente")
