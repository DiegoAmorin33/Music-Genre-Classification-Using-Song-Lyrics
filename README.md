# Clasificador y recomendador musical por letras

Aplicación de Machine Learning y Procesamiento de Lenguaje Natural (NLP) que, a partir de un fragmento de letra:

1. **Predice el género musical** entre 8 géneros: Bachata, Blues, Cumbia, Flamenco, Pop, Rock, Salsa y Trap.
2. **Recomienda la letra más parecida** de ese género, usando similitud coseno.

Proyecto del bootcamp **Data Science and Machine Learning de 4Geeks Academy** (enero de 2026), hecho en pareja.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![spaCy](https://img.shields.io/badge/spaCy-09A3D5?style=for-the-badge&logo=spacy&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

---

## Cómo funciona

1. **Datos:** 1.039 letras de canciones etiquetadas por género, unas 125 por género (`src/lyrics,label.txt`).
2. **Limpieza:** minúsculas, eliminación de signos, repeticiones y muletillas ("oh", "yeah"…), stopwords y tokenización con **spaCy**.
3. **Vectorización:** **TF-IDF** con unigramas y bigramas (máximo 5.000 términos).
4. **Modelo:** **Naive Bayes multinomial** (scikit-learn), entrenado con el 70 % de los datos.
5. **Recomendación:** la letra del usuario se compara por **similitud coseno** con las del género predicho y se muestra la más parecida.
6. **App:** interfaz web en **Streamlit** (`src/app.py`).

## Resultados

Sobre el 30 % de prueba (304 letras), el modelo acierta en torno al **37 %**. Con 8 géneros, acertar al azar sería un 12,5 %.

- Funciona mejor con géneros de vocabulario muy marcado: **Flamenco**, **Rock** y **Trap**.
- Le cuesta distinguir **Pop** y **Blues**, que comparten vocabulario con otros géneros.

En el notebook (`src/explore.ipynb`) también se probó `CountVectorizer`, con un resultado similar (≈ 42 %).

### Próximos pasos

- Ampliar el dataset, sobre todo en los géneros con peores resultados.
- Probar otros modelos (regresión logística, SVM) y embeddings de frases.
- Validación cruzada en lugar de una sola partición.

## Cómo ejecutarlo

Requisitos: Python 3.11.

```bash
pip install -r requirements.txt
streamlit run src/app.py
```

## Estructura

```
src/
├── app.py              # App de Streamlit
├── explore.ipynb       # Exploración, limpieza y entrenamiento
├── model.pkl           # Modelo Naive Bayes entrenado
├── vectorizer.pkl      # Vectorizador TF-IDF
├── label_encoder.pkl   # Codificador de etiquetas
└── lyrics,label.txt    # Dataset
```

## Equipo

- Diego Amorin — [GitHub](https://github.com/DiegoAmorin33) · [LinkedIn](https://www.linkedin.com/in/diego-amorin/)
- David — [GitHub](https://github.com/davidheram)
