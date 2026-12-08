import os
import streamlit as st
from sentence_transformers import SentenceTransformer
from rag_motor import MODELO_EMB, cargar_y_fragmentar, buscar_similares, consultar_llm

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

pregunta = st.text_input("Escribe tu consulta sobre normativa laboral:", placeholder="Ej: ¿Cuánto dura el periodo de prueba?")

if st.button("Consultar", type="primary"):
    if not pregunta.strip():
        st.warning("Escribe una pregunta primero.")
    elif not api_key.strip():
        st.error("Ingresa tu API Key de OpenRouter en la barra lateral.")
    else:
        with st.spinner("Buscando en la normativa y generando respuesta..."):
            modelo = obtener_modelo()
            chunks = cargar_y_fragmentar("./data", tamano_chunk=tamano_chunk)
            fragmentos = buscar_similares(pregunta, chunks, modelo, k=k)
            respuesta = consultar_llm(pregunta, fragmentos, api_key, modelo_llm)

        st.subheader("Respuesta:")
        st.info(respuesta)

        st.subheader("Fragmentos recuperados (Evidencia):")
        for i, frag in enumerate(fragmentos, 1):
            titulo = f"#{i} | {frag['archivo']} — Sección: {frag['seccion']} (Similitud: {frag['puntaje']:.2f})"
            with st.expander(titulo):
                st.write(frag["texto"])