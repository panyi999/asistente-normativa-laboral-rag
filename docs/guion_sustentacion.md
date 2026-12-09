# Guion de sustentación (5–7 minutos)

Cada diapositiva tiene un tiempo aproximado y lo que se dice. Al final están las preguntas probables del profesor con su respuesta corta: **los tres integrantes deben poder responder todas**, porque la sustentación es individual.

---

## Diapositivas

### 1. Título (15 s)
*Asistente Inteligente de Normativa Laboral para PyMEs basado en RAG.* Opción 8. Nombres del grupo.

### 2. El problema (45 s)
- Las PyMEs no tienen abogado laboral; el dueño o el contador resuelve dudas del CST a diario.
- Equivocarse cuesta: indemnizaciones, sanción de un día de salario por cada día de retardo en las cesantías.
- ChatGPT y similares **alucinan y no citan**. Ejemplo real de nuestras pruebas: sin documentos, el modelo dijo que el periodo de prueba de un contrato de 6 meses puede ser "hasta 2 meses"; el máximo legal es 36 días.

### 3. La solución: RAG (45 s)
- Recuperar primero los artículos relevantes, luego generar la respuesta **solo** con ellos.
- Tres guardarraíles en el prompt: usar solo los fragmentos, citar `[archivo, sección]`, y si no hay evidencia responder exactamente "No tengo información suficiente…".
- Por qué no fine-tuning: caro, hay que reentrenar con cada reforma y no garantiza citas. Con RAG, actualizar la ley = editar un archivo.

### 4. Arquitectura (60 s)
Mostrar el diagrama del informe (sección 3).
- Documentos Markdown → fragmentación por artículo (chunk 1500, solape 150) → embeddings MiniLM multilingüe (384 dimensiones, corre en CPU, gratis).
- Pregunta → embedding → similitud coseno → top-4 fragmentos → prompt → `gpt-4o-mini` (temperatura 0) por OpenRouter → respuesta con citas.
- Interfaz en Streamlit con parámetros en vivo.

### 5. Demostración en vivo (90 s)
Con `streamlit run app.py` y la casilla **"Comparar con el LLM sin RAG"** activada:
1. *¿Cuánto dura el periodo de prueba en un contrato a término fijo de 6 meses?* → con RAG cita el Art. 2 y aplica el 20 %; sin RAG dice "hasta 2 meses".
2. *¿Cuáles son las tarifas del impuesto de renta que debe declarar una PyME ante la DIAN?* → con RAG se abstiene; sin RAG inventa porcentajes.
3. Abrir los fragmentos recuperados para mostrar la evidencia y el puntaje de similitud.

> Plan B si falla internet: mostrar `results/corridas/C5_chunk1500.json` y `C4_sin_rag.json` con las mismas preguntas ya respondidas.

### 6. Experimentos (45 s)
9 preguntas (4 directas, 2 multi-documento, 3 fuera del corpus) × 5 configuraciones. Métricas: recuperación, corrección (juez LLM), cobertura, respaldo de citas y abstención.

### 7. Resultados (60 s)
Tabla 6.1 del informe.
- Mejor configuración C5: corrección global **0,89** frente a **0,39** del LLM sin RAG.
- Abstención correcta **100 %** con RAG frente a **0 %** sin RAG.
- Hallazgo principal: el **tamaño del chunk** decide. Con 1000 caracteres los artículos se parten y el dato clave se pierde; con 1500 cada artículo queda casi siempre entero.

### 8. Conclusiones y limitaciones (40 s)
- RAG con modelos baratos y gratuitos reduce las alucinaciones y da citas verificables.
- Punto débil: condiciones numéricas (P6, dotación con 2 meses) → siguiente paso, reglas de sistema experto o un modelo más grande.
- Corpus pequeño; el documento de jornada no incluye aún la reforma laboral (Ley 2466 de 2025). Actualizarlo es solo editar el archivo.

---

## Preguntas probables y respuestas cortas

**¿Qué es un embedding?**
Un vector de números (aquí 384) que representa el significado de un texto. Textos con significado parecido quedan cerca en ese espacio, aunque usen palabras distintas.

**¿Cómo se mide la similitud?**
Similitud coseno: el coseno del ángulo entre los dos vectores. Como los normalizamos, basta con el producto punto. 1 = mismo significado, 0 = sin relación.

**¿Por qué ese modelo de embeddings?**
Es multilingüe (el corpus está en español), pequeño (corre en CPU), gratuito y es un modelo estándar de Sentence-Transformers.

**¿Por qué chunk de 1500?**
Lo medimos: con 1000 se partían tres de los nueve artículos y el sistema se abstenía en preguntas que sí tenían respuesta (corrección 0,72). Con 1500 casi todos los artículos quedan completos y la corrección sube a 0,89.

**¿Qué pasa si subo k?**
Entra más contexto: aumenta la probabilidad de traer el fragmento correcto (útil en preguntas de dos documentos), pero también entra ruido y el prompt es más largo y caro. Con k = 2 la recuperación cayó a 0,75.

**¿Qué es el solape y para qué sirve?**
Texto repetido entre dos fragmentos consecutivos del mismo artículo, para que una idea que queda justo en el corte aparezca completa en al menos uno de los dos.

**¿Cómo evitan las alucinaciones?**
(1) El LLM solo recibe los fragmentos recuperados, (2) el prompt le prohíbe usar conocimiento externo, (3) debe citar archivo y sección, (4) si no hay evidencia, mensaje fijo de abstención, y (5) temperatura 0. Medido: 3 de 3 abstenciones correctas.

**¿Por qué temperatura 0?**
Para que la respuesta sea lo más determinista posible: siempre la opción más probable, sin creatividad. Es lo que se quiere en un dominio legal y para que los experimentos sean reproducibles.

**¿Cómo evaluaron si las respuestas eran correctas?**
Con un juez LLM que compara contra la respuesta esperada (1 / 0,5 / 0) y una regla fija: abstenerse ante una pregunta que sí tiene respuesta vale 0. Las justificaciones del juez quedan guardadas en `results/corridas` para revisión manual.

**¿Por qué falla P6?**
No es un problema de búsqueda: el fragmento correcto llega. El modelo razona mal la condición "más de 3 meses". Lo resolvería una regla de sistema experto o un modelo más grande.

**¿Cuánto cuesta?**
Embeddings: gratis y locales. LLM: una corrida completa de los 5 experimentos (45 respuestas + sus evaluaciones) costaron menos de 0,05 USD.

**¿Qué diferencia hay con fine-tuning?**
Fine-tuning cambia los pesos del modelo con ejemplos; es caro, hay que repetirlo cuando cambia la ley y no da citas. RAG deja el modelo igual y le entrega la información en el momento de la pregunta.

**¿Se podría correr sin internet?**
Los embeddings ya corren locales. El LLM se podría cambiar por uno local (por ejemplo con Ollama) modificando solo la función que llama al modelo.
