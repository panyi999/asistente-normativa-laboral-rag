# Resumen de métricas

Modelo LLM: `openai/gpt-4o-mini` · Juez: `openai/gpt-4o-mini` · Embeddings: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` · Temperatura 0

| config | rag | tamano_chunk | solape | k | n_chunks | recall_recuperacion | correccion_respondibles | cobertura | respaldo_citas | abstencion_correcta | correccion_global | latencia_media_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1_base | True | 1000 | 150 | 4 | 12 | 1.0 | 0.583 | 0.667 | 0.667 | 1.0 | 0.722 | 2.26 |
| C2_chunk400 | True | 400 | 100 | 4 | 29 | 0.75 | 0.583 | 0.833 | 0.833 | 1.0 | 0.722 | 2.232 |
| C3_k2 | True | 1000 | 150 | 2 | 12 | 0.75 | 0.5 | 0.667 | 0.667 | 1.0 | 0.667 | 1.6 |
| C4_sin_rag | False | - | - | - | - | - | 0.417 | 1.0 | 0.0 | 0.0 | 0.389 | 2.531 |
| C5_chunk1500 | True | 1500 | 150 | 4 | 10 | 1.0 | 0.833 | 1.0 | 1.0 | 1.0 | 0.889 | 2.114 |
