# Asistente de Normativa Laboral para PyMEs (RAG + Streamlit)

Aplicación de Inteligencia Artificial basada en **Generación Aumentada por Recuperación (RAG)** que responde consultas sobre normativa laboral colombiana para PyMEs, citando el documento y la sección de origen y absteniéndose de responder si no existe evidencia suficiente.

Proyecto Final – Sistemas Inteligentes Computacionales 2026 (Opción 8).

---

### Estructura del Proyecto

```text
asistente-normativa-laboral-rag/
├── data/                                      # Documentos normativos en Markdown (base de conocimiento)
│   ├── 01_contratos_y_periodo_prueba.md
│   ├── 02_jornada_laboral_y_recargos.md
│   └── 03_prestaciones_sociales_y_licencias.md
├── results/
│   ├── benchmark_preguntas.md                 # Banco de 9 preguntas con respuestas esperadas
│   ├── preguntas_evaluacion.json              # El mismo banco en JSON, con las fuentes esperadas
│   ├── corridas/                              # Una corrida JSON por configuración experimental
│   ├── resumen_metricas.csv                   # Tabla de métricas por configuración
│   └── resumen_metricas.md
├── docs/                                      # Informe final (PDF y Word), versión Markdown y figuras
├── rag_motor.py                               # Lectura, chunking, embeddings, recuperación y LLM
├── app.py                                     # Interfaz web en Streamlit
├── experimentos.py                            # Evaluación reproducible de configuraciones
├── requirements.txt                           # Dependencias de Python
└── README.md
```

---

### Requisitos

- Python 3.10 o superior (probado con Python 3.14 en Windows 11).
- Conexión a internet: la primera ejecución descarga el modelo de embeddings (~470 MB) desde Hugging Face y el LLM se consulta por la API de OpenRouter.
- Una API key de [OpenRouter](https://openrouter.ai/keys). El modelo por defecto es `openai/gpt-4o-mini`; correr los experimentos completos cuesta menos de 0,05 USD.

### Instalación

```bash
git clone https://github.com/panyi999/asistente-normativa-laboral-rag.git
cd asistente-normativa-laboral-rag

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

> Si solo tienes CPU y quieres evitar descargar PyTorch con CUDA (~2 GB), instala primero la versión CPU:
> `pip install torch --index-url https://download.pytorch.org/whl/cpu` y luego `pip install -r requirements.txt`.

### Configurar la API key

La clave **no** se guarda en el repositorio. Defínela como variable de entorno en la terminal donde vas a ejecutar:

```powershell
# Windows (PowerShell)
$env:OPENROUTER_API_KEY = "tu-clave"
```

```bash
# Linux / macOS
export OPENROUTER_API_KEY="tu-clave"
```

También se puede pegar directamente en la barra lateral de la interfaz.

### Ejecutar la interfaz web

```bash
streamlit run app.py
```

Se abre en `http://localhost:8501`. En la barra lateral se pueden ajustar en vivo:

| Parámetro | Por defecto | Efecto |
|---|---|---|
| Modelo LLM | `openai/gpt-4o-mini` | Cualquier modelo disponible en OpenRouter |
| k | 4 | Número de fragmentos recuperados que se pasan al LLM |
| Tamaño de chunk | 1500 caracteres | Tamaño máximo de cada fragmento (se corta por palabras, dentro de cada artículo) |
| Solape | 150 caracteres | Texto repetido entre fragmentos consecutivos de un mismo artículo |
| Comparar con el LLM sin RAG | desactivado | Muestra lado a lado la respuesta del mismo modelo sin documentos |

La respuesta aparece con sus citas `[archivo, sección]` y debajo se pueden desplegar los fragmentos recuperados con su similitud coseno.

### Reproducir los experimentos

```bash
python experimentos.py                              # las 5 configuraciones
python experimentos.py --configs C1_base C5_chunk1500   # solo algunas
```

| Config | Descripción |
|---|---|
| C1_base | RAG, chunk 1000, solape 150, k=4 (configuración inicial) |
| C2_chunk400 | RAG, chunk 400, solape 100, k=4 |
| C3_k2 | RAG, chunk 1000, solape 150, k=2 |
| C4_sin_rag | El mismo LLM sin documentos (línea base para medir alucinaciones) |
| C5_chunk1500 | RAG, chunk 1500, solape 150, k=4 (configuración final) |

El script usa temperatura 0 y un juez LLM (`openai/gpt-4o-mini`) para puntuar la corrección frente a la respuesta esperada. Escribe `results/corridas/<config>.json` (respuesta, fragmentos, métricas y justificación del juez por pregunta) y la tabla resumen en `results/resumen_metricas.csv` y `.md`. Como el LLM es un servicio externo, al repetir la corrida pueden aparecer pequeñas variaciones en la redacción de las respuestas.

### Agregar documentos

Basta con poner nuevos archivos `.md` en `data/` usando `# Título` para el documento y `## Artículo N. Nombre` para cada sección; el índice se reconstruye en cada consulta.
