import os
import re
import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# ==================================================
# CONFIGURACIÓN
# ==================================================

TEXT_DIR = r"C:\Users\MI PC\OneDrive\A limpiar"

N_TOPICS = 12        # luego puedes probar 8, 10, 12...
TOP_WORDS = 15

# ==================================================
# STOPWORDS
# ==================================================

stopwords_es = sorted(list(set([
# -------------------------
# CONECTORES DISCURSIVOS (muy frecuentes en habla)
# -------------------------
"además","aparte","asimismo","de hecho","es decir","en fin","en realidad",
"en serio","en plan","en ese sentido","por cierto","por ejemplo","por eso",
"por tanto","sin embargo","al final","al menos","al principio", "__", "the",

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
"cuenta","sino","hacen","ves", "ver", "_", "fuera", "vemos", "haya", "contra", "mía", "entre",
"gracias",
"favor",
"sería",
"tenéis",
"ahorita",
"güey",
"pedo",
"chingo",
"fucking"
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


# ==================================================
# LEER CORPUS
# ==================================================

documentos = []
canales = []
archivos = []

for canal in os.listdir(TEXT_DIR):

    canal_path = os.path.join(TEXT_DIR, canal)

    if not os.path.isdir(canal_path):
        continue

    for archivo in os.listdir(canal_path):

        if archivo.endswith(".txt"):

            ruta = os.path.join(canal_path, archivo)

            try:

                with open(ruta, encoding="utf-8") as f:

                    texto = f.read()

                    texto = texto.lower()

                    texto = re.sub(r"\d+", " ", texto)
                    texto = re.sub(r"[^\w\sáéíóúüñ]", " ", texto)
                    texto = re.sub(r"\s+", " ", texto)

                    if len(texto) > 100:

                        documentos.append(texto)
                        canales.append(canal)
                        archivos.append(archivo)

            except Exception as e:

                print("Error:", archivo)

print(f"\nDocumentos cargados: {len(documentos)}")

# ==================================================
# MATRIZ DOCUMENTO-TÉRMINO
# ==================================================

vectorizer = CountVectorizer(

    stop_words=list(stopwords_es),

    min_df=5,      # aparece al menos en 5 documentos
    max_df=0.80,   # aparece en menos del 80%

    ngram_range=(1,1)
)

dtm = vectorizer.fit_transform(documentos)

print("\nTamaño matriz:")
print(dtm.shape)

# ==================================================
# LDA GLOBAL
# ==================================================

lda = LatentDirichletAllocation(

    n_components=N_TOPICS,

    random_state=42,

    learning_method="batch"
)

lda.fit(dtm)

# ==================================================
# PALABRAS POR TÓPICO
# ==================================================

feature_names = vectorizer.get_feature_names_out()

resultados = []

for topic_idx, topic in enumerate(lda.components_):

    top_indices = topic.argsort()[-TOP_WORDS:][::-1]

    print(f"\nTOPIC {topic_idx}\n")

    for idx in top_indices:

        palabra = feature_names[idx]
        peso = topic[idx]

        print(palabra)

        resultados.append({

            "topic": topic_idx,
            "word": palabra,
            "word_prob_topic": peso

        })

# ==================================================
# EXPORTAR TOPICS
# ==================================================

topics_df = pd.DataFrame(resultados)

topics_df.to_csv(

    "topics_globales12.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nCSV generado: topics_globales12.csv")

# ==================================================
# GAMMA DOCUMENTO-TOPIC
# ==================================================

gamma = lda.transform(dtm)

gamma_df = pd.DataFrame(gamma)

gamma_df["canal"] = canales
gamma_df["archivo"] = archivos

gamma_df.to_csv(

    "gamma_documentos12.csv",

    index=False,

    encoding="utf-8-sig"
)

print("CSV generado: gamma_documentos12.csv")