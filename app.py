import os
import streamlit as st
from sentence_transformers import SentenceTransformer
from rag_motor import (
    MODELO_EMB,
    cargar_y_fragmentar,
    buscar_similares,
    consultar_llm,
    consultar_llm_sin_rag,
)

st.set_page_config(page_title="Asistente Laboral PyMEs", page_icon="⚖️", layout="wide")
st.title("Asistente de Normativa Laboral para PyMEs")


@st.cache_resource
def obtener_modelo():
    return SentenceTransformer(MODELO_EMB)


with st.sidebar:
    st.header("Configuración RAG")
    api_key = st.text_input("OpenRouter API Key", value=os.environ.get("OPENROUTER_API_KEY", ""), type="password")
    modelo_llm = st.text_input("Modelo LLM", value="openai/gpt-4o-mini")

    st.divider()
    k = st.slider("Fragmentos a recuperar (k)", min_value=1, max_value=8, value=4)
    tamano_chunk = st.slider("Tamaño de chunk (caracteres)", min_value=400, max_value=2000, value=1000, step=200)
    solape = st.slider("Solape entre chunks (caracteres)", min_value=0, max_value=300, value=150, step=50)

    st.divider()
    comparar = st.checkbox("Comparar con el LLM sin RAG", value=False,
                           help="Muestra también lo que responde el mismo modelo sin documentos.")

pregunta = st.text_input("Escribe tu consulta sobre normativa laboral:", placeholder="Ej: ¿Cuánto dura el periodo de prueba?")

if st.button("Consultar", type="primary"):
    if not pregunta.strip():
        st.warning("Escribe una pregunta primero.")
    elif not api_key.strip():
        st.error("Ingresa tu API Key de OpenRouter en la barra lateral.")
    else:
        try:
            with st.spinner("Buscando en la normativa y generando respuesta..."):
                modelo = obtener_modelo()
                chunks = cargar_y_fragmentar("./data", tamano_chunk=tamano_chunk, solape=solape)
                fragmentos = buscar_similares(pregunta, chunks, modelo, k=k)
                respuesta = consultar_llm(pregunta, fragmentos, api_key, modelo_llm)
                respuesta_sin_rag = consultar_llm_sin_rag(pregunta, api_key, modelo_llm) if comparar else None
        except Exception as e:
            st.error(f"No se pudo completar la consulta: {e}")
            st.stop()

        if comparar:
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Con RAG")
                st.info(respuesta)
            with col2:
                st.subheader("LLM sin RAG")
                st.warning(respuesta_sin_rag)
        else:
            st.subheader("Respuesta:")
            st.info(respuesta)

        st.caption(f"{len(chunks)} chunks indexados · k={k} · chunk={tamano_chunk} · solape={solape}")
        st.subheader("Fragmentos recuperados (Evidencia):")
        for i, frag in enumerate(fragmentos, 1):
            titulo = f"#{i} | {frag['archivo']} — Sección: {frag['seccion']} (Similitud: {frag['puntaje']:.2f})"
            with st.expander(titulo):
                st.write(frag["texto"])
