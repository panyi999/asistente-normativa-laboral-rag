# Asistente de Normativa Laboral para PyMEs (RAG + Streamlit)

Aplicación de Inteligencia Artificial basada en **Generación Aumentada por Recuperación (RAG)** que responde consultas sobre normativa laboral para PyMEs, citando exactamente el documento y la sección de origen y absteniéndose de responder si no existe evidencia suficiente.

---

### Estructura del Proyecto

```text
asistente-normativa-laboral-rag/
├── data/                                      # Documentos normativos en Markdown
│   ├── 01_contratos_y_periodo_prueba.md
│   ├── 02_jornada_laboral_y_recargos.md
│   └── 03_prestaciones_sociales_y_licencias.md
├── results/
│   └── benchmark_preguntas.md                 # Preguntas de evaluación
├── rag_motor.py                               # Lógica de lectura, chunking, embeddings y LLM
├── app.py                                     # Interfaz web en Streamlit
├── requirements.txt                           # Dependencias de Python
└── README.md                                  # Guía de instalación y ejecución