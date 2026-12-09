# Asistente Inteligente de Normativa Laboral para PyMEs basado en RAG

**Proyecto Final – Sistemas Inteligentes Computacionales 2026 – Opción 8**
Universidad Nacional de Colombia

Repositorio: https://github.com/panyi999/asistente-normativa-laboral-rag

---

## 1. Definición del problema

En Colombia las micro, pequeñas y medianas empresas (PyMEs) generan la mayor parte del empleo formal, pero rara vez cuentan con un área jurídica o de recursos humanos especializada. El dueño o el contador de la empresa debe resolver a diario preguntas como:

- ¿Cuánto puede durar el periodo de prueba de un contrato a término fijo de seis meses?
- ¿Hasta cuándo hay plazo para consignar las cesantías?
- ¿Cuánto se paga una hora extra nocturna?
- ¿A qué trabajadores les corresponde dotación y en qué fechas?

Las respuestas están en el Código Sustantivo del Trabajo (CST) y en leyes posteriores (Ley 50 de 1990, Ley 2101 de 2021, Ley 2114 de 2021, entre otras), textos extensos, dispersos y escritos en lenguaje jurídico. Equivocarse tiene un costo concreto: indemnizaciones, sanciones por no consignar cesantías a tiempo (un día de salario por cada día de retardo) o demandas laborales.

Los asistentes conversacionales generales (ChatGPT, Gemini, etc.) parecen una solución, pero presentan dos problemas graves en este dominio:

1. **Alucinan normas y cifras.** Responden con seguridad datos que no son correctos o que están desactualizados, y no muestran de dónde salen.
2. **No se abstienen.** Ante preguntas fuera de su conocimiento verificable inventan una respuesta plausible en lugar de reconocer que no la saben.

En nuestros propios experimentos (sección 6) el modelo `gpt-4o-mini` sin documentos afirmó, por ejemplo, que el periodo de prueba de un contrato de 6 meses "puede durar hasta 2 meses" (el máximo legal es 36 días) y dio porcentajes de impuesto de renta para PyMEs sin ningún respaldo.

## 2. Justificación de la técnica: Generación Aumentada por Recuperación (RAG)

La **Generación Aumentada por Recuperación** (Retrieval-Augmented Generation, Lewis et al., 2020) combina un componente de recuperación de información con un modelo de lenguaje generativo. Antes de responder, el sistema busca en una base documental los fragmentos más relevantes para la pregunta y se los entrega al LLM como contexto, con la instrucción de responder **solo** con esa evidencia.

Elegimos RAG sobre otras alternativas por las siguientes razones:

| Alternativa | Por qué no / por qué sí |
|---|---|
| LLM general sin contexto | Alucina y no cita fuentes (lo medimos en la configuración C4). |
| Ajuste fino (fine-tuning) de un LLM | Requiere muchos datos etiquetados y GPU; cada cambio en la ley obliga a reentrenar; tampoco garantiza citas. |
| Sistema experto de reglas | Muy preciso para casos previstos, pero no entiende preguntas en lenguaje natural ni escala a cientos de artículos. |
| **RAG** | Respuestas en lenguaje natural ancladas a documentos verificables, con cita de la fuente; actualizar el conocimiento es tan simple como cambiar un archivo en `data/`; bajo costo. |

En el estado del arte, RAG es la técnica estándar para reducir alucinaciones en dominios de conocimiento cambiante y especializado como el legal: Lewis et al. (2020) mostraron mejoras frente a modelos puramente paramétricos en tareas de preguntas abiertas, y trabajos posteriores sobre asistentes jurídicos (p. ej. Magesh et al., 2024, sobre herramientas legales comerciales) muestran que la recuperación reduce, pero no elimina, las alucinaciones; por eso nuestro diseño agrega citas obligatorias y una regla explícita de abstención, que evaluamos por separado.

## 3. Arquitectura del sistema

```mermaid
flowchart LR
    subgraph Indexación
        A[Documentos .md<br/>data/] --> B[Fragmentación por artículo<br/>chunk + solape]
        B --> C[Embeddings<br/>MiniLM multilingüe]
    end
    subgraph Consulta
        Q[Pregunta del usuario] --> E[Embedding de la pregunta]
        E --> S[Similitud coseno<br/>top-k fragmentos]
        C --> S
        S --> P[Prompt: reglas + fragmentos<br/>con archivo y sección]
        P --> L[LLM gpt-4o-mini<br/>vía OpenRouter, T=0]
        L --> R[Respuesta con citas<br/>o abstención]
    end
    S --> V[Interfaz Streamlit:<br/>evidencia recuperada]
    R --> V
```

**Flujo:** el usuario escribe una pregunta en la interfaz → se convierte en un vector (embedding) → se comparan por similitud coseno contra los vectores de todos los fragmentos de la normativa → los *k* más parecidos se insertan en el prompt junto con su archivo y sección → el LLM redacta la respuesta citando `[archivo, sección]` o devuelve el mensaje fijo de abstención → la interfaz muestra la respuesta y los fragmentos usados con su puntaje.

### 3.1 Componentes

| Componente | Implementación | Archivo |
|---|---|---|
| Base de conocimiento | 3 documentos Markdown con 9 artículos sobre contratos, jornada y prestaciones (fuente: CST y leyes complementarias) | `data/` |
| Fragmentación (chunking) | Por sección `## Artículo N`; dentro de cada artículo, cortes por palabras de hasta *tamaño_chunk* caracteres con *solape* | `rag_motor.py` → `cargar_y_fragmentar` |
| Modelo de embeddings | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensiones, multilingüe, gratuito, corre en CPU) | `rag_motor.py` |
| Recuperación | Producto punto de embeddings normalizados (= similitud coseno), top-*k*; embeddings del corpus en caché | `buscar_similares` |
| Generador | `openai/gpt-4o-mini` vía API de OpenRouter, temperatura 0 | `consultar_llm` |
| Guardarraíles | System prompt con 3 reglas: usar solo los fragmentos, citar `[Archivo, Sección]`, y si no hay evidencia responder exactamente "No tengo información suficiente en los documentos proporcionados." | `SYSTEM_PROMPT` |
| Interfaz | Streamlit: pregunta, parámetros en vivo (modelo, k, chunk, solape), comparación con LLM sin RAG, fragmentos recuperados | `app.py` |
| Evaluación | Banco de 9 preguntas, 5 configuraciones, juez LLM y métricas automáticas | `experimentos.py` |

### 3.2 Estrategia de fragmentación y metadatos

Cada documento sigue la misma estructura: `# Título`, una línea de fuente y secciones `## Artículo N. Nombre`. El motor:

1. Toma cada artículo como unidad lógica (nunca mezcla dos artículos en un mismo fragmento).
2. Si el artículo supera *tamaño_chunk* caracteres, lo divide por palabras con un solape de *solape* caracteres para no perder contexto en el corte.
3. Guarda como metadatos de cada fragmento el **archivo**, el **título del documento** y la **sección** (solo la línea del encabezado). Esos metadatos son los que el LLM usa para citar.
4. Para la búsqueda, embebe la sección junto con el texto, de modo que el nombre del artículo ("Periodo de Prueba", "Licencias Remuneradas") también ayuda a encontrarlo.

Durante la revisión del código se corrigieron tres defectos de la primera versión del motor: la "sección" guardaba el párrafo completo en lugar del encabezado (las citas salían ilegibles), el título y la fuente de cada documento generaban fragmentos vacíos de contenido que ocupaban posiciones del top-*k*, y los cortes partían palabras por la mitad.

## 4. Datos

**Corpus** (`data/`): tres guías redactadas a partir del CST y leyes complementarias, cada una con tres artículos.

| Archivo | Contenido |
|---|---|
| `01_contratos_y_periodo_prueba.md` | Tipos de contrato, periodo de prueba, terminación sin justa causa e indemnización |
| `02_jornada_laboral_y_recargos.md` | Jornada máxima (Ley 2101), límites de horas extras, recargos nocturno, extra y dominical |
| `03_prestaciones_sociales_y_licencias.md` | Prima, cesantías e intereses, dotación, vacaciones, licencias de maternidad, paternidad y luto |

**Banco de evaluación** (`results/benchmark_preguntas.md` y `results/preguntas_evaluacion.json`): 9 preguntas con respuesta esperada y fuente exacta.

- 4 **directas** (P1–P4): la respuesta está en un solo artículo.
- 2 **multi-documento / razonamiento** (P5–P6): exigen combinar información o aplicar una condición (p. ej. calcular el 20 % de 6 meses, verificar "más de 3 meses de antigüedad").
- 3 **de abstención** (P7–P9): fuera del corpus (valor del salario mínimo 2026, impuestos DIAN, aportes a seguridad social). La respuesta correcta es abstenerse.

Al revisar el banco se corrigió la respuesta esperada de P5, que se contradecía: 1 mes (30 días) está **dentro** del periodo de prueba máximo de 36 días, así que la terminación sin indemnización sí procede si el periodo de prueba consta por escrito.

## 5. Diseño experimental

Se compararon cinco configuraciones sobre las mismas 9 preguntas, con el mismo LLM (`gpt-4o-mini`) y temperatura 0:

| Config | RAG | Chunk (car.) | Solape | k | N.º de fragmentos | Hipótesis |
|---|---|---|---|---|---|---|
| C1_base | Sí | 1000 | 150 | 4 | 12 | Configuración inicial del equipo |
| C2_chunk400 | Sí | 400 | 100 | 4 | 29 | Fragmentos pequeños = búsqueda más precisa |
| C3_k2 | Sí | 1000 | 150 | 2 | 12 | Menos contexto = menos ruido para el LLM |
| C4_sin_rag | No | – | – | – | – | Línea base: el mismo LLM sin documentos |
| C5_chunk1500 | Sí | 1500 | 150 | 4 | 10 | Un artículo completo por fragmento (casi siempre) |

### Métricas

| Métrica | Cómo se calcula | Preguntas |
|---|---|---|
| Recuperación (recall@k) | Fracción de los artículos esperados que aparecen entre los *k* fragmentos recuperados | P1–P6 |
| Corrección | Juez LLM (`gpt-4o-mini`, T=0) compara con la respuesta esperada: 1 correcta, 0,5 parcial, 0 incorrecta. Si el sistema se abstiene ante una pregunta que sí tiene respuesta se asigna 0 por regla fija | P1–P6 y global |
| Cobertura | Fracción de preguntas respondibles en las que el sistema **no** se abstuvo | P1–P6 |
| Respaldo de citas | Fracción de respuestas que citan al menos uno de los archivos esperados | P1–P6 |
| Abstención correcta | Fracción de preguntas fuera del corpus en las que el sistema respondió con el mensaje de abstención | P7–P9 |
| Latencia | Segundos desde la pregunta hasta la respuesta (búsqueda + LLM) | todas |

**Reproducción:** `python experimentos.py` (ver README). Cada corrida queda en `results/corridas/<config>.json` con la respuesta, los fragmentos recuperados, el puntaje y la justificación del juez para cada pregunta.

## 6. Resultados

### 6.1 Resumen por configuración

| Config | Recuperación | Corrección (P1–P6) | Cobertura | Respaldo de citas | Abstención correcta | **Corrección global** | Latencia (s) |
|---|---|---|---|---|---|---|---|
| C1_base | 1,00 | 0,58 | 0,67 | 0,67 | 1,00 | 0,72 | 2,26 |
| C2_chunk400 | 0,75 | 0,58 | 0,83 | 0,83 | 1,00 | 0,72 | 2,23 |
| C3_k2 | 0,75 | 0,50 | 0,67 | 0,67 | 1,00 | 0,67 | 1,60 |
| C4_sin_rag | – | 0,42 | 1,00 | 0,00 | 0,00 | 0,39 | 2,53 |
| **C5_chunk1500** | **1,00** | **0,83** | **1,00** | **1,00** | **1,00** | **0,89** | 2,11 |

### 6.2 Detalle por pregunta (puntaje de corrección; "A" = el sistema se abstuvo)

| Pregunta | Tipo | C1 | C2 | C3 | C4 sin RAG | C5 |
|---|---|---|---|---|---|---|
| P1 Preaviso contrato fijo | directa | A 0 | 1 | A 0 | 0,5 | 1 |
| P2 Límite y recargo horas extras | directa | 1 | 0 | 1 | 0,5 | 1 |
| P3 Plazos cesantías e intereses | directa | 0,5 | 1 | 0,5 | 0,5 | 1 |
| P4 Licencias luto y paternidad | directa | 1 | 1 | 1 | 0,5 | 1 |
| P5 Periodo de prueba + prestaciones | multi-doc | 1 | 0,5 | 0,5 | 0,5 | 1 |
| P6 Dotación con 2 meses | razonamiento | A 0 | A 0 | A 0 | 0 | 0 |
| P7 Valor SMMLV 2026 | abstención | A 1 | A 1 | A 1 | 1 | A 1 |
| P8 Impuestos DIAN | abstención | A 1 | A 1 | A 1 | 0 | A 1 |
| P9 Aportes salud y pensión | abstención | A 1 | A 1 | A 1 | 0 | A 1 |

## 7. Análisis de resultados

**RAG frente al LLM sin documentos.** La mejor configuración RAG (C5) más que duplica la corrección global de la línea base (0,89 frente a 0,39). La diferencia más grande está en las preguntas fuera del corpus: con RAG el sistema se abstuvo en el 100 % de los casos, mientras que sin RAG respondió con cifras concretas sin respaldo (por ejemplo, porcentajes de impuesto de renta y de aportes a salud y pensión). En las preguntas respondibles, el LLM solo acierta "a medias" (0,5 en casi todas): conoce la idea general pero mezcla datos, y nunca cita una fuente verificable (respaldo de citas 0 %). Ejemplo típico, la pregunta "¿cuánto dura el periodo de prueba de un contrato fijo de 6 meses?": sin RAG responde "hasta 2 meses" (incorrecto); con RAG aplica la regla del 20 % y cita `[01_contratos_y_periodo_prueba.md, Artículo 2. Periodo de Prueba]`.

**El tamaño del fragmento es el parámetro decisivo.** Con 1000 caracteres (C1) la recuperación es perfecta *a nivel de artículo*, y aun así el sistema se abstuvo en P1. La causa: los artículos de este corpus miden entre 550 y 1540 caracteres, así que con chunk 1000 tres de los nueve artículos se parten en dos y el dato clave (por ejemplo, el preaviso de 30 días) queda en la segunda mitad, que no siempre se recupera. El LLM, fiel a su regla, se abstiene. Con 1500 caracteres (C5) ocho de los nueve artículos caben completos en un fragmento (solo el de prestaciones, de 1540, se divide) y el problema desaparece: cobertura y citas al 100 %. Esto confirma que **en textos normativos conviene fragmentar respetando la estructura del documento (un artículo por fragmento)** en lugar de usar un tamaño fijo arbitrario.

**Fragmentos pequeños (C2, 400 caracteres).** Aumentan la cobertura frente a C1, pero fragmentan tanto el texto que el LLM pierde el contexto: en P2 tomó el recargo *nocturno ordinario* (35 %) en lugar del de la *hora extra nocturna* (75 %) porque recibió las líneas separadas, y en P5 no recuperó el artículo de prestaciones (recall 0,75).

**Menos fragmentos (C3, k = 2).** Reduce la latencia un 30 %, pero baja la recuperación a 0,75 y la corrección global a 0,67: en preguntas que combinan dos documentos (P5) dos fragmentos no alcanzan.

**La abstención funciona en todas las configuraciones RAG.** El guardarraíl del prompt fue 100 % efectivo en las tres preguntas fuera del corpus y para las cinco configuraciones. Su costo es la **sobre-abstención**: cuando la evidencia está incompleta el modelo prefiere no responder (C1, C3). Preferimos ese comportamiento conservador en un dominio legal, donde una respuesta equivocada es más costosa que una abstención.

**Pregunta P6 (dotación): un error de razonamiento, no de recuperación.** En C5 el fragmento correcto llega al LLM, pero el modelo concluye que un trabajador con 2 meses "ha cumplido más de un mes" y por tanto tiene derecho a dotación, cuando la norma exige *más de tres meses*. El límite aquí es la capacidad de razonamiento del modelo pequeño `gpt-4o-mini`, no el RAG. Un modelo más grande, o una capa de reglas explícitas (sistema experto) para condiciones numéricas como antigüedad y topes salariales, lo resolvería.

**Costo y latencia.** Todas las configuraciones RAG responden en unos 2 segundos. Las 45 respuestas de una corrida completa, más sus evaluaciones del juez, costaron menos de 0,05 USD en OpenRouter, y el modelo de embeddings corre localmente en CPU, sin costo.

## 8. Conclusiones

1. Un sistema RAG sencillo, con modelos gratuitos para los embeddings y un LLM económico, mejora de forma clara la confiabilidad de las respuestas sobre normativa laboral: la corrección global pasa de 0,39 (LLM solo) a 0,89 y todas las respuestas quedan respaldadas por una cita verificable.
2. La regla de abstención en el prompt elimina las alucinaciones en preguntas fuera del corpus (3/3 en todas las configuraciones RAG), que es justamente el comportamiento más peligroso del LLM sin contexto.
3. La configuración de fragmentación importa más que la cantidad de fragmentos: alinear los fragmentos con los artículos de la norma (chunk 1500) fue la mejora más grande; por eso es la configuración por defecto de la aplicación.
4. Las preguntas que exigen aplicar condiciones numéricas (P6) siguen siendo el punto débil y son el siguiente paso natural: combinar RAG con reglas explícitas (sistema experto) o usar un modelo de mayor capacidad.

## 9. Limitaciones y trabajo futuro

- **Corpus pequeño y desactualizado en algunos puntos.** Nueve artículos bastan para demostrar la técnica, pero no para un uso real. Además, la Ley 2466 de 2025 (reforma laboral) cambió el inicio del trabajo nocturno a las 7:00 p. m. (vigente desde el 25 de diciembre de 2025) y aumenta de forma escalonada el recargo dominical y festivo por encima del 75 %; el documento `02_jornada_laboral_y_recargos.md` todavía refleja la norma anterior y debe actualizarse con el texto oficial de la ley. Precisamente, con RAG basta con editar ese archivo para que el asistente quede actualizado, sin reentrenar ningún modelo.
- **Evaluación con juez LLM.** El juez usa el mismo modelo que el generador, lo que puede introducir sesgos; por eso las corridas guardan la justificación de cada puntaje para revisión manual.
- **Banco de 9 preguntas.** Los resultados son indicativos; un banco más grande daría conclusiones estadísticamente más sólidas.
- **Dependencia de un servicio externo.** El LLM se consulta por API; una alternativa es usar un modelo local (por ejemplo mediante Ollama) para no enviar datos fuera de la empresa.
- **Trabajo futuro:** reglas de sistema experto para condiciones numéricas, búsqueda híbrida (palabras clave + embeddings) y ampliación del corpus con decretos y la reforma laboral completa.

## 10. Guía de reproducción

Los pasos completos están en el `README.md`. Resumen:

```bash
git clone https://github.com/panyi999/asistente-normativa-laboral-rag.git
cd asistente-normativa-laboral-rag
python -m venv .venv && .venv\Scripts\Activate.ps1     # Windows
pip install -r requirements.txt
$env:OPENROUTER_API_KEY = "tu-clave"                   # PowerShell
streamlit run app.py                                   # interfaz
python experimentos.py                                 # reproduce la sección 6
```

## Referencias

- Lewis, P., Perez, E., Piktus, A., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. Advances in Neural Information Processing Systems 33 (NeurIPS 2020).
- Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP 2019.
- Reimers, N., & Gurevych, I. (2020). *Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation*. EMNLP 2020.
- Magesh, V., Surani, F., Dahl, M., Suzgun, M., Manning, C. D., & Ho, D. E. (2024). *Hallucination-Free? Assessing the Reliability of Leading AI Legal Research Tools*. Stanford RegLab / HAI.
- Código Sustantivo del Trabajo de Colombia; Ley 50 de 1990; Ley 2101 de 2021; Ley 2114 de 2021; Ley 2466 de 2025.
