import os
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# =====================================================
# CONFIG
# =====================================================

TEXT_DIR = r"C:\Users\MI PC\OneDrive\A limpiar"

NUM_TOPICS = 12
TOP_WORDS = 15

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
"dejar","deja","dejan",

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
"dios","mío", "ahorita",
"neta",
"vatos",
"pelón",
"forest",
"saludos",
"comentario",
"comentarios",
"canal", "pinches",
"wey",
"güey",
"morras",
"morras",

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
"cuenta","sino","hacen","ves", "ver", "_", "fuera", "vemos", "haya", "contra", "mía"
])))
# -------------------------
# FUNCIONES

# =====================================================
# CARGAR DOCUMENTOS
# =====================================================

documents = []
channels = []
doc_names = []

print("🔍 Explorando carpeta...\n")

for canal in os.listdir(TEXT_DIR):

    canal_path = os.path.join(TEXT_DIR, canal)

    if not os.path.isdir(canal_path):
        continue

    archivos = os.listdir(canal_path)

    print(f"📁 Canal: {canal} ({len(archivos)} archivos encontrados)")

    validos = 0

    for file in archivos:

        if file.endswith(".es") or file.endswith(".txt"):

            file_path = os.path.join(canal_path, file)

            try:

                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:

                    text = f.read().strip().lower()

                    normalizacion = {

                        "hombres": "hombre",
                        "mujeres": "mujer",

                        "feministas": "feminista",

                        "políticos": "político",
                        "políticas": "política",

                        "empresarios": "empresario",

                        "historias": "historia",

                        "parejas": "pareja",

                        "valores": "valor",

                        "comentarios": "comentario",

                        "vídeos": "video",
                        "videos": "video"
                    }

                    for origen, destino in normalizacion.items():
                        text = text.replace(origen, destino)

                    if len(text) > 50:

                        documents.append(text)
                        channels.append(canal)
                        doc_names.append(file)

                        validos += 1

            except Exception as e:

                print(f"❌ Error leyendo {file}: {e}")

    print(f"✔️ Documentos válidos: {validos}")

print("\n📄 Total documentos cargados:", len(documents))

if len(documents) == 0:
    raise ValueError("❌ No se han cargado documentos.")

# =====================================================
# VECTORIZACIÓN
# =====================================================

vectorizer = CountVectorizer(

    stop_words=stop_words_es,

    max_df=0.85,
    min_df=3,

    max_features=5000,

    ngram_range=(1,2),

    token_pattern=r"(?u)\b[a-záéíóúñü]+\b"

)

X = vectorizer.fit_transform(documents)

print("📊 Shape matriz:", X.shape)

# =====================================================
# LDA
# =====================================================

lda = LatentDirichletAllocation(

    n_components=NUM_TOPICS,

    random_state=42,

    learning_method="batch"

)

lda.fit(X)

# =====================================================
# NOMBRES FEATURES
# =====================================================

feature_names = vectorizer.get_feature_names_out()

# =====================================================
# TOPICS POR DOCUMENTO
# =====================================================

doc_topic_matrix = lda.transform(X)

# =====================================================
# DATAFRAME DOCUMENTOS
# =====================================================

df_docs = pd.DataFrame(doc_topic_matrix)

df_docs.columns = [f"topic_{i}" for i in range(NUM_TOPICS)]

df_docs["canal"] = channels
df_docs["doc"] = doc_names

# =====================================================
# MEDIA DE TOPICS POR CANAL
# =====================================================

topic_cols = [f"topic_{i}" for i in range(NUM_TOPICS)]

df_canal = df_docs.groupby("canal")[topic_cols].mean()

# =====================================================
# TABLA SEMÁNTICA FINAL
# =====================================================

semantic_rows = []

for canal in df_canal.index:

    for topic_idx in range(NUM_TOPICS):

        # -------------------------
        # PROBABILIDAD DEL TOPIC EN EL CANAL
        # -------------------------

        topic_prob_channel = df_canal.loc[canal, f"topic_{topic_idx}"]

        # -------------------------
        # PALABRAS DEL TOPIC
        # -------------------------

        topic = lda.components_[topic_idx]

        topic_prob_words = topic / topic.sum()

        top_indices = topic.argsort()[-TOP_WORDS:][::-1]

        for rank, word_idx in enumerate(top_indices):

            word = feature_names[word_idx]

            word_prob = topic_prob_words[word_idx]

            semantic_rows.append({

                "canal": canal,

                "topic": topic_idx,

                "topic_prob_canal": round(float(topic_prob_channel), 6),

                "rank_palabra": rank + 1,

                "palabra": word,

                "prob_palabra_topic": round(float(word_prob), 6)

            })

# =====================================================
# DATAFRAME FINAL
# =====================================================

df_semantic = pd.DataFrame(semantic_rows)

# =====================================================
# EXPORTAR CSV
# =====================================================

output_path = os.path.join(TEXT_DIR, "red_semantica_topics.csv")

df_semantic.to_csv(

    output_path,

    index=False,

    encoding="utf-8-sig"

)

print("\n✅ CSV generado:")
print(output_path)

# =====================================================
# EXPORT EXTRA OPCIONAL
# =====================================================

docs_output = os.path.join(TEXT_DIR, "documentos_topics.csv")

df_docs.to_csv(

    docs_output,

    index=False,

    encoding="utf-8-sig"

)

print("\n✅ CSV documentos generado:")
print(docs_output)

print("\n🎉 TODO TERMINADO") 