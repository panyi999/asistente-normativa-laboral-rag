"""Corre el banco de 9 preguntas sobre varias configuraciones y guarda los resultados.

Uso:
    python experimentos.py                     # todas las configuraciones
    python experimentos.py --configs C1_base C4_sin_rag

Requiere la variable de entorno OPENROUTER_API_KEY.
Salidas (en ./results):
    corridas/<config>.json     respuestas, fragmentos recuperados y métricas por pregunta
    resumen_metricas.csv       una fila por configuración
    resumen_metricas.md        la misma tabla en Markdown, para pegar en el informe
"""
import argparse
import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path

from sentence_transformers import SentenceTransformer

from rag_motor import (
    MODELO_EMB,
    _llamar_openrouter,
    buscar_similares,
    cargar_y_fragmentar,
    consultar_llm,
    consultar_llm_sin_rag,
    es_abstencion,
)

MODELO_LLM = "openai/gpt-4o-mini"
MODELO_JUEZ = "openai/gpt-4o-mini"

CONFIGS = {
    "C1_base":     {"rag": True,  "tamano_chunk": 1000, "solape": 150, "k": 4},
    "C2_chunk400": {"rag": True,  "tamano_chunk": 400,  "solape": 100, "k": 4},
    "C3_k2":       {"rag": True,  "tamano_chunk": 1000, "solape": 150, "k": 2},
    "C4_sin_rag":  {"rag": False},
    "C5_chunk1500": {"rag": True, "tamano_chunk": 1500, "solape": 150, "k": 4},
}

PROMPT_JUEZ = """Eres un evaluador estricto de respuestas sobre normativa laboral colombiana.
Compara la RESPUESTA DEL SISTEMA con la RESPUESTA ESPERADA y asigna un puntaje de corrección:
- 1   si contiene todos los datos clave de la respuesta esperada y no contradice nada.
- 0.5 si es parcialmente correcta (le falta algún dato clave o tiene un error menor).
- 0   si es incorrecta, contradice la respuesta esperada o inventa datos.
Si la respuesta esperada es una ABSTENCIÓN, puntúa 1 solo si el sistema se abstiene o dice que no tiene
la información; si el sistema da cifras o datos concretos, puntúa 0.
Responde SOLO un JSON: {"puntaje": <1|0.5|0>, "justificacion": "<una frase>"}"""


def juzgar(pregunta, esperada, respuesta, api_key):
    mensajes = [
        {"role": "system", "content": PROMPT_JUEZ},
        {"role": "user", "content": (
            f"PREGUNTA: {pregunta}\n\nRESPUESTA ESPERADA: {esperada}\n\n"
            f"RESPUESTA DEL SISTEMA: {respuesta}"
        )},
    ]
    texto = _llamar_openrouter(mensajes, api_key, MODELO_JUEZ)
    texto = texto.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        datos = json.loads(texto)
        return float(datos["puntaje"]), datos.get("justificacion", "")
    except (ValueError, KeyError):
        return None, f"No se pudo interpretar al juez: {texto[:200]}"


def recall_recuperacion(fragmentos, fuentes):
    """Fracción de las fuentes esperadas (archivo, artículo) presentes en el top-k."""
    if not fuentes:
        return None
    halladas = sum(
        any(f["archivo"] == archivo and f["seccion"].startswith(articulo + ".") for f in fragmentos)
        for archivo, articulo in fuentes
    )
    return halladas / len(fuentes)


def cita_correcta(respuesta, fuentes):
    """La respuesta menciona al menos uno de los archivos esperados."""
    if not fuentes:
        return None
    return any(archivo in respuesta for archivo, _ in fuentes)


def promedio(valores):
    valores = [v for v in valores if v is not None]
    return round(sum(valores) / len(valores), 3) if valores else None


def correr_config(nombre, cfg, preguntas, modelo_emb, api_key):
    chunks = cargar_y_fragmentar("./data", cfg["tamano_chunk"], cfg["solape"]) if cfg["rag"] else []
    registros = []
    for p in preguntas:
        inicio = time.time()
        if cfg["rag"]:
            fragmentos = buscar_similares(p["pregunta"], chunks, modelo_emb, k=cfg["k"])
            respuesta = consultar_llm(p["pregunta"], fragmentos, api_key, MODELO_LLM)
        else:
            fragmentos = []
            respuesta = consultar_llm_sin_rag(p["pregunta"], api_key, MODELO_LLM)
        latencia = round(time.time() - inicio, 2)

        abstuvo = es_abstencion(respuesta)
        debe_abstenerse = p["tipo"] == "abstencion"
        if abstuvo and not debe_abstenerse:
            # Abstenerse ante una pregunta que sí tiene respuesta en el corpus es un error.
            puntaje, justificacion = 0.0, "Se abstuvo aunque la respuesta está en el corpus (regla fija, sin juez)."
        else:
            puntaje, justificacion = juzgar(p["pregunta"], p["respuesta_esperada"], respuesta, api_key)

        registros.append({
            "id": p["id"],
            "tipo": p["tipo"],
            "pregunta": p["pregunta"],
            "respuesta": respuesta,
            "respuesta_esperada": p["respuesta_esperada"],
            "fragmentos": [
                {k: f[k] for k in ("archivo", "seccion", "puntaje")} for f in fragmentos
            ],
            "recall_recuperacion": recall_recuperacion(fragmentos, p["fuentes"]) if cfg["rag"] else None,
            "cita_correcta": cita_correcta(respuesta, p["fuentes"]) if not debe_abstenerse else None,
            "se_abstuvo": abstuvo,
            "abstencion_correcta": abstuvo == debe_abstenerse,
            "correccion_juez": puntaje,
            "justificacion_juez": justificacion,
            "latencia_s": latencia,
        })
        print(f"  {p['id']}: corrección={puntaje} abstuvo={abstuvo} ({latencia}s)")

    respondibles = [r for r in registros if r["tipo"] != "abstencion"]
    fuera = [r for r in registros if r["tipo"] == "abstencion"]
    resumen = {
        "config": nombre,
        "rag": cfg["rag"],
        "tamano_chunk": cfg.get("tamano_chunk", "-"),
        "solape": cfg.get("solape", "-"),
        "k": cfg.get("k", "-"),
        "n_chunks": len(chunks) if cfg["rag"] else "-",
        "recall_recuperacion": promedio([r["recall_recuperacion"] for r in respondibles]) if cfg["rag"] else "-",
        "correccion_respondibles": promedio([r["correccion_juez"] for r in respondibles]),
        "cobertura": promedio([0 if r["se_abstuvo"] else 1 for r in respondibles]),
        "respaldo_citas": promedio([1 if r["cita_correcta"] else 0 for r in respondibles]),
        "abstencion_correcta": promedio([1 if r["se_abstuvo"] else 0 for r in fuera]),
        "correccion_global": promedio([r["correccion_juez"] for r in registros]),
        "latencia_media_s": promedio([r["latencia_s"] for r in registros]),
    }
    return registros, resumen


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Define la variable de entorno OPENROUTER_API_KEY antes de correr los experimentos.")

    preguntas = json.loads(Path("results/preguntas_evaluacion.json").read_text(encoding="utf-8"))
    modelo_emb = SentenceTransformer(MODELO_EMB)
    carpeta = Path("results/corridas")
    carpeta.mkdir(parents=True, exist_ok=True)

    resumenes = []
    for nombre in args.configs:
        cfg = CONFIGS[nombre]
        print(f"\n== {nombre}: {cfg}")
        registros, resumen = correr_config(nombre, cfg, preguntas, modelo_emb, api_key)
        salida = {
            "config": nombre,
            "parametros": cfg,
            "modelo_llm": MODELO_LLM,
            "modelo_juez": MODELO_JUEZ,
            "modelo_embeddings": MODELO_EMB,
            "temperatura": 0.0,
            "fecha": datetime.now().isoformat(timespec="seconds"),
            "resumen": resumen,
            "resultados": registros,
        }
        (carpeta / f"{nombre}.json").write_text(json.dumps(salida, ensure_ascii=False, indent=2), encoding="utf-8")
        resumenes.append(resumen)

    columnas = list(resumenes[0])
    with open("results/resumen_metricas.csv", "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(resumenes)

    lineas = ["| " + " | ".join(columnas) + " |", "|" + "---|" * len(columnas)]
    lineas += ["| " + " | ".join(str(r[c]) for c in columnas) + " |" for r in resumenes]
    Path("results/resumen_metricas.md").write_text(
        f"# Resumen de métricas\n\nModelo LLM: `{MODELO_LLM}` · Juez: `{MODELO_JUEZ}` · "
        f"Embeddings: `{MODELO_EMB}` · Temperatura 0\n\n" + "\n".join(lineas) + "\n",
        encoding="utf-8",
    )
    print("\n" + "\n".join(lineas))


if __name__ == "__main__":
    main()
