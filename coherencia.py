import os
import re
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

from gensim.corpora.dictionary import Dictionary
from gensim.models.coherencemodel import CoherenceModel
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel
# -----------------------------------
# CONFIG
# -----------------------------------

TEXT_DIR = r"C:\Users\MI PC\OneDrive\A limpiar"

TOPIC_RANGE = [2,4,6,8,10,12,15]

# -----------------------------------
# STOPWORDS
# -----------------------------------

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
"menos","tanto","tenés","vos","después","acá", "haces", "t", "y", "cerca",
"cuenta","sino","hacen","ves", "ver", "_", "fuera", "vemos", "haya", "contra", "mía", "entre"
])))

# -----------------------------------
# LIMPIEZA
# -----------------------------------

def limpiar(texto):

    texto = texto.lower()

    texto = re.sub(r"http\S+", "", texto)

    texto = re.sub(r"[^a-záéíóúñü\s]", " ", texto)

    texto = re.sub(r"\s+", " ", texto)

    return texto

# -----------------------------------
# RESULTADOS
# -----------------------------------

resultados = []

# -----------------------------------
# RECORRER CANALES
# -----------------------------------

for canal in os.listdir(TEXT_DIR):

    canal_path = os.path.join(TEXT_DIR, canal)

    if not os.path.isdir(canal_path):
        continue

    print(f"\n📁 Analizando canal: {canal}")

    documentos = []

    for file in os.listdir(canal_path):

        if file.endswith(".es") or file.endswith(".txt"):

            file_path = os.path.join(canal_path, file)

            try:

                with open(file_path, encoding="utf-8") as f:

                    texto = limpiar(f.read())

                    if len(texto.split()) > 30:

                        documentos.append(texto)

            except:
                pass

    print(f"📄 Documentos válidos: {len(documentos)}")

    if len(documentos) < 20:
        continue

    # -----------------------------------
    # TOKENIZAR
    # -----------------------------------

    tokenizados = [
        [w for w in doc.split() if w not in stop_words_es]
        for doc in documentos
    ]

    dictionary = Dictionary(tokenizados)

    corpus = [dictionary.doc2bow(text) for text in tokenizados]

    # -----------------------------------
    # PROBAR DISTINTOS TOPICS
    # -----------------------------------

    coherencias = []

    for n_topics in TOPIC_RANGE:
        print(f"   🔹 Topics: {n_topics}")

        vectorizer = CountVectorizer(
            stop_words=stop_words_es,
            max_df=0.85,
            min_df=2
            )

        X = vectorizer.fit_transform(documentos)

        lda = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42
        )

        lda.fit(X)

        palabras = vectorizer.get_feature_names_out()

        topics = []

        for topic in lda.components_:

            top_words = [
                palabras[i]
                for i in topic.argsort()[-10:]
            ]

            topics.append(top_words)

        coherence_model = CoherenceModel(
            topics=topics,
            texts=tokenizados,
            dictionary=dictionary,
            coherence='c_v',
            processes=1
        )

        coherence = coherence_model.get_coherence()

        coherencias.append(coherence)

        resultados.append({
                "canal": canal,
                "topics": n_topics,
                "coherence": coherence
            })

    
    # -----------------------------------
    # GRÁFICO
    # -----------------------------------

    plt.figure(figsize=(8,5))

    plt.plot(TOPIC_RANGE, coherencias, marker="o")

    plt.title(f"Coherencia topics - {canal}")

    plt.xlabel("Número de topics")

    plt.ylabel("Coherencia")

    plt.grid(True)

    plt.show()

# -----------------------------------
# EXPORTAR CSV
# -----------------------------------

df = pd.DataFrame(resultados)

df.to_csv("coherencia_topics.csv", index=False)

print("\n✅ Coherencias guardadas")