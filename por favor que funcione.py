import os
import re
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# =====================================================
# CONFIGURACIÓN GENERAL
# =====================================================

TEXT_DIR = r"C:\Users\MI PC\OneDrive\A limpiar"

TOP_WORDS = 15

# =====================================================
# NÚMERO ÓPTIMO DE TOPICS POR CANAL
# (calculado previamente mediante coherencia)
# =====================================================

NUM_TOPICS_CANAL = {

    "Alvaro Reyes Limpio": 10,
    "EL TEMACH LIMPIO": 15,
    "InfoVlogger Limpio": 2,
    "JJR Limpio": 10,
    "Libertad Limpio": 8,
    "Llados Limpio": 12,
    "Pedro Buerbaum Limpio": 15,
    "Roma Limpio": 8,
    "UTBH Limpio": 12,
    "WWS Limpio": 15
}

# =====================================================
# STOPWORDS
# =====================================================

stop_words_es = sorted(list(set([
# -------------------------
# CONECTORES DISCURSIVOS (muy frecuentes en habla)
# -------------------------
"además","aparte","asimismo","de hecho","es decir","en fin","en realidad",
"en serio","en plan","en ese sentido","por cierto","por ejemplo","por eso",
"por tanto","sin embargo","al final","al menos","al principio", 

# -------------------------
# VERBOS COMODÍN (muy contaminantes en LDA)
# -------------------------
"puede","pueden","podría","podrían","poder",
"deber","debe","deben","debería",
"ir","vas","van","vamos","fui",
"venir","viene","vienen",
"llegar","llega","llegan",
"salir","sale","salen",
"quedar","queda","quedan",
"seguir","sigue","siguen",
"llevar","lleva","llevan",
"dejar","deja","dejan", "final", "paso", "puedas", "empieza", "repente"

# -------------------------
# INTENSIFICADORES VACÍOS
# -------------------------
"muy","muchísimo","muchísima","muchísimos","muchísimas",
"super","súper","mega","literal","literalmente",
"real","realmente","total","totalmente",
"absoluto","absolutamente",

# -------------------------
# DISCURSO ORAL / RELLENO
# -------------------------
"bueno","vale","claro","sí","no","pues","o sea",
"digamos","entiendes","entiendo","sabes","sabéis",
"¿sabes?","¿entiendes?","¿vale?","¿no?",
"mira","mira esto","escucha","escuchad",
"vamos a ver","te voy a decir","te digo",

# -------------------------
# EXPRESIONES REPETIDAS EN TU CORPUS
# -------------------------
"todo","todos","todas",
"bien","mejor","peor",
"cosas","cosa","tema","temas",
"gente","persona","personas",

# -------------------------
# MULETILLAS MANOSFERA / COACHING
# -------------------------
"bro","hermano","máquina","máquinas",
"crack","joder","hostia","coño","cabrón",
"compa","compadre","compas",
"vato","morra","morras",
"chico","chica","chicos","chicas",

# -------------------------
# TIEMPO / FRECUENCIA (ruido)
# -------------------------
"siempre","nunca","muchas veces","a veces",
"todo el rato","cada vez",

# -------------------------
# REDUNDANCIAS COMUNES
# -------------------------
"cualquier cosa","todo esto","todo eso",
"este tipo","ese tipo",

# -------------------------
# MÁS INGLÉS QUE SE TE CUELA
# -------------------------
"so","just","like","don","don’t","know","yeah","oh",

# -------------------------
# RUIDO TÉCNICO ADICIONAL
# -------------------------
"rt", "amp",
"ahí","algún","allá","allí","ante","aquí","así","aunque","bajo",
"conmigo","contigo",
"cual","cuales","cualquier",
"cuanta","cuantas","cuanto","cuantos",
"dos","durante",
"él","ella","ellas","ello","ellos",
"esa","esas","ese","eso","esos",
"esta","está","están","estado","estamos",
"estas","estás","este","esto","estos",
"etcétera",
"había","han","has","hasta","hay","he","hemos","hoy",
"le","les","lo","los",
"más","mí","mis","mismo",
"mucho","muchos",
"nada","nadie",
"nos","nosotros","nuestra","nuestro",
"os",
"otra","otro","otros",
"poco",
"qué","quien","quién","quienes","quiénes",
"sea","ser",
"sido","siempre","sin","sobre",
"son","soy","su","sus",
"también","tampoco","tan",
"ti",
"tu","tus",
"usted","ustedes",
"ya","yo", "se", "para", "tú", "si", "cuando", "pero", "entonces", "con", "una", "uno", 
"por", "que", "me", "a ver", "algo", "a", "el", "la", "los", "tiene", "tenemos",
"tienen", "tienes", "te", "nos", "os", "va", "en", "per", "ni", "o", "a", "estoy", "parece", "tengo", "demás",
"mes", "estaba", "people", "s", "era", "dejé", "quiere", "alguien", "algo", "eres", "toda", "es", "desde", "cómo", "uno", 
"dijo", "donde", "tengo", "vosotros", "sólo", "con", "mi", "decir", "muchas", "y", "de", "al", "e", "luego", "unos", "un",
"la", "los", "unas", "un", "como", "las", "ahora", "del", "hecho", "después", "ok", "estar", "hemos", "han", "he", "porque", 
"cada", "solo", "puedo", "tal", "bastante", "antes", "habría", "ha", "tener", "venga", "puedo", "dicen", "incluso",

# VERBOS / VARIANTES QUE NO METÍ YO
"creo","digo","dije","dice","dices","dicho","diciendo",
"hace","hacer","haciendo",
"iba","voy",
"veo","visto",
"dar","da",
"poner",
"pasar","pasado",
"querer","quiero","quieres",
"saber","sabes",
"tenía",
"decía",
"hablar","hablando",
"sé",

# FRECUENTES
"tema","temas","forma","manera","tipo",
"ejemplo","caso","casos","parte","lado",
"momento","día","días","año","años","vez","veces",

# MULETILLAS QUE NO METÍ YO
"ah","eh","oye","vale","okey","okay",
"tío","tía","tíos","tías",
"rollo","plan","digamos",
"básicamente","simplemente",
"claro","bueno","pues","o sea",

# RUIDO DISCURSIVO
"verdad","realidad","sentido","problema","situación",
"montón","cosita","cositas",
"madre","madre mía",
"dios","mío",

# YOUTUBE
"canal","contenido","vídeo","vídeos","programa",
"directo","youtube","suscribiros",

# PUBLICIDAD
"link","enlace","código","descuento",
"patrocina","proteínas",

# INGLÉS (yo añadí otros distintos)
"i","you","that","this","it","and","of","to","in","is","we","on","for",

# TÉCNICO / OTROS
"igual","mucha","tal","puedes","fue","pasa","tenemos",
"menos","tanto","tenés","vos","después","acá",
"cuenta","sino","hacen","ves", "ver", "_", "fuera", "vemos", "haya", "contra", "mía", "entre"
])))

# =====================================================
# NORMALIZACIÓN MANUAL
# =====================================================

normalizacion = {

    "hombres": "hombre",
    "mujeres": "mujer",

    "feministas": "feminista",

    "historias": "historia",

    "parejas": "pareja",

    "relaciones": "relación",

    "empresarios": "empresario",

    "comentarios": "comentario",

    "videos": "video",
    "vídeos": "video",

    "amigos": "amigo",

    "padres": "padre",

    "hijos": "hijo",

    "valores": "valor"
}

# =====================================================
# FILAS DEL CSV FINAL
# =====================================================

rows = []

# =====================================================
# RECORRER CANALES
# =====================================================

for canal in os.listdir(TEXT_DIR):

    canal_path = os.path.join(TEXT_DIR, canal)

    if not os.path.isdir(canal_path):
        continue

    print("\n" + "="*60)
    print(f"📁 CANAL: {canal}")

    documents = []

    # =================================================
    # LEER DOCUMENTOS DEL CANAL
    # =================================================

    for file in os.listdir(canal_path):

        if file.endswith(".txt") or file.endswith(".es"):

            file_path = os.path.join(canal_path, file)

            try:

                with open(
                    file_path,
                    "r",
                    encoding="utf-8",
                    errors="ignore"
                ) as f:

                    text = f.read().lower().strip()

                    # =================================
                    # NORMALIZAR
                    # =================================

                    for origen, destino in normalizacion.items():

                        text = re.sub(
                            rf"\b{origen}\b",
                            destino,
                            text
                        )

                    # =================================
                    # GUARDAR DOCUMENTO
                    # =================================

                    if len(text) > 50:

                        documents.append(text)

            except Exception as e:

                print(f"❌ Error leyendo {file}: {e}")

    print(f"📄 Documentos válidos: {len(documents)}")

    # =================================================
    # COMPROBAR DOCUMENTOS
    # =================================================

    if len(documents) < 10:

        print("⚠️ Muy pocos documentos")
        continue

    # =================================================
    # NÚMERO TOPICS DEL CANAL
    # =================================================

    NUM_TOPICS = NUM_TOPICS_CANAL[canal]

    print(f"🔹 Topics óptimos: {NUM_TOPICS}")

    # =================================================
    # VECTORIZADOR
    # =================================================

    vectorizer = CountVectorizer(

        stop_words=stop_words_es,

        max_df=0.85,
        min_df=3,

        max_features=5000,

        ngram_range=(1,2),

        token_pattern=r"(?u)\b[a-záéíóúñü]+\b"
    )

    X = vectorizer.fit_transform(documents)

    print(f"📊 Matriz: {X.shape}")

    # =================================================
    # MODELO LDA INDIVIDUAL
    # =================================================

    lda = LatentDirichletAllocation(

        n_components=NUM_TOPICS,

        random_state=42,

        learning_method="batch"
    )

    lda.fit(X)

    print("✅ LDA completado")

    # =================================================
    # EXTRAER FEATURES
    # =================================================

    feature_names = vectorizer.get_feature_names_out()

    # =================================================
    # EXTRAER TOPICS
    # =================================================

    for topic_idx, topic in enumerate(lda.components_):

        topic_probs = topic / topic.sum()

        top_indices = topic.argsort()[-TOP_WORDS:][::-1]

        print(f"\n🧠 Topic {topic_idx}")

        for rank, word_idx in enumerate(top_indices):

            word = feature_names[word_idx]

            prob = round(
                float(topic_probs[word_idx]),
                6
            )

            print(f"   {word} ({prob})")

            rows.append({

                "canal": canal,

                "topic": topic_idx,

                "rank_palabra": rank + 1,

                "word": word,

                "word_prob_topic": prob
            })

# =====================================================
# CREAR DATAFRAME FINAL
# =====================================================

df_final = pd.DataFrame(rows)

# =====================================================
# EXPORTAR CSV
# =====================================================

output_path = os.path.join(
    TEXT_DIR,
    "topics_por_canal.csv"
)

df_final.to_csv(

    output_path,

    index=False,

    encoding="utf-8-sig"
)

# =====================================================
# FINAL
# =====================================================

print("\n" + "="*60)
print("🎉 CSV FINAL GENERADO")
print(output_path)
print("="*60)