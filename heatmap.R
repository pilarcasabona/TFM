rm(list = ls())

library(readr)
library(tidyverse)
library(pheatmap)
library(viridis)

# =====================================
# CARGAR CSV
# =====================================

datos <- read.csv(
  "C:/Users/MI PC/OneDrive/A limpiar/topics_por_canal.csv",
  stringsAsFactors = FALSE
)

palabras_heatmap <- c(
  
  # masculinidad / relaciones
  "sexo",
  "mujer",
  "hombre",
  "pareja",
  "relación",
  "atracción",
  "seducción",
  "alto valor",
  "amor",
  
  # política / ideología
  "feminismo",
  "género",
  "violencia",
  "izquierda",
  "derecha",
  "corrupción",
  "gobierno",
  "política",
  "sociedad",
  
  # emprendimiento / dinero
  "empresa",
  "mercado",
  "inversión",
  "negocio",
  "dinero",
  "productividad",
  "rutina",
  "disciplina",
  
  # espiritualidad / motivación
  "espiritual",
  "jesus",
  "biblia",
  "propósito",
  
  # desarrollo personal
  "éxito",
  "libertad",
  "valor",
  "mentalidad"
)

# =====================================
# FILTRAR PALABRAS
# =====================================

datos <- datos %>%
  
  dplyr::filter(
    word %in% palabras_heatmap
  )

# =====================================
# CALCULAR Z-SCORES
# =====================================

datos <- datos %>%
  
  group_by(word) %>%
  
  mutate(
    z_score = scale(word_prob_topic)[,1]
  ) %>%
  
  ungroup()

# =====================================
# CREAR MATRIZ
# =====================================

matriz <- datos %>%
  
  group_by(canal, word) %>%
  
  summarise(
    z_score = mean(z_score),
    .groups = "drop"
  ) %>%
  
  pivot_wider(
    
    names_from = word,
    
    values_from = z_score
  )

# =====================================
# CONVERTIR A DATAFRAME
# =====================================

matriz <- as.data.frame(matriz)

# =====================================
# RENOMBRAR CANALES
# =====================================

matriz$canal <- recode(
  
  matriz$canal,
  
  "JJR Limpio" = "Juan Ramón Rallo",
  "UTBH Limpio" = "Un Tío Blanco Hetero",
  "WWS Limpio" = "Wall Street Wolverine",
  "EL TEMACH LIMPIO" = "El Temach",
  "Pedro Buerbaum Limpio" = "Pedro Buerbaum",
  "Alvaro Reyes Limpio" = "Álvaro Reyes",
  "Roma Limpio" = "Roma Gallardo",
  "Llados Limpio" = "Amadeo Llados",
  "Libertad Limpio" = "Libertad y Lo Que Surja",
  "InfoVlogger Limpio" = "InfoVlogger"
)

# =====================================
# FILAS = CANALES
# =====================================

rownames(matriz) <- matriz$canal

# =====================================
# ELIMINAR COLUMNA CANAL
# =====================================

matriz$canal <- NULL

# =====================================
# MATRIZ NUMÉRICA
# =====================================

matriz <- as.matrix(matriz)

# =====================================
# REEMPLAZAR NA
# =====================================

matriz[is.na(matriz)] <- 0

# =====================================
# EXPORTAR PNG
# =====================================

png(
  "C:/Users/MI PC/OneDrive/Documentos/heatmap_vertical.png",
  
  width = 3000,
  height = 4200,
  
  res = 300
)

# =====================================
# HEATMAP VERTICAL
# =====================================

pheatmap(
  
  matriz,
  
  cluster_rows = TRUE,
  cluster_cols = TRUE,
  
  fontsize_row = 11,
  fontsize_col = 12,
  
  show_rownames = TRUE,
  show_colnames = TRUE,
  
  angle_col = 45,
  
  border_color = NA,
  
  color = colorRampPalette(
    c("blue", "white", "red")
  )(100),
  
  main = "Heatmap semántico de canales manosféricos"
)

dev.off()