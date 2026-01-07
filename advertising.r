library(neuralnet)

url_reg <- "https://raw.githubusercontent.com/selva86/datasets/master/Advertising.csv"
data_reg <- read.csv(url_reg)[,-1] # On retire la colonne d'index

data_reg_clean <- as.data.frame(lapply(data_reg, as.numeric)) # tout à numérique
data_reg_clean <- na.omit(data_reg_clean) # supprime na

# Normalisation
maxs <- apply(data_reg_clean, 2, max)
mins <- apply(data_reg_clean, 2, min)
data_scaled <- as.data.frame(scale(data_reg_clean, center = mins, scale = maxs - mins))

# Split
train_idx <- sample(seq_len(nrow(data_scaled)), 0.7 * nrow(data_scaled))
train <- data_scaled[train_idx, ]
test <- data_scaled[-train_idx, ]

# entraînement PMC et RL normale
model_reg <- neuralnet(sales ~ ., data = train, hidden = c(4, 2), linear.output = TRUE) # linear.output = TRUE pour la régression
model_lm <- lm(sales ~ ., data = train)


# --- ÉVALUATION PMC ---
pred_scaled_nn <- predict(model_reg, test)
pred_final_nn <- pred_scaled_nn*(maxs["sales"] - mins["sales"]) + mins["sales"]

# --- ÉVALUATION RÉGRESSION LINÉAIRE ---
pred_scaled_lm <- predict(model_lm, test)
pred_final_lm <- pred_scaled_lm*(maxs["sales"] - mins["sales"]) + mins["sales"]

# Valeurs réelles pour comparaison
actual_final <- test$sales * (maxs["sales"] - mins["sales"]) + mins["sales"]

# Calcul des RMSE pour les deux modèles
rmse_nn <- sqrt(mean((actual_final - pred_final_nn)^2))
mae_nn <- mean(abs(actual_final - pred_final_nn))
rmse_lm <- sqrt(mean((actual_final - pred_final_lm)^2)) 
mae_lm <- mean(abs(actual_final - pred_final_lm))


cat("PMC - RMSE :", round(rmse_nn, 2), "\n")
cat("Régression Linéaire - RMSE :", round(rmse_lm, 2), "\n")
cat("PMC - MAE  :", round(mae_nn, 2), "\n")
cat("Régression Linéaire - MAE :", round(mae_lm, 2), "\n")

# Comparaison visuelle
par(mfrow=c(1,2)) 
plot(actual_final, pred_final_nn, main="PMC: Réel vs Prédit", col="#2b2b6d", pch=19)
abline(0, 1, col="red")
plot(actual_final, pred_final_lm, main="LM: Réel vs Prédit", col="#146114", pch=19)
abline(0, 1, col="red")


plot(data_reg_clean$sales )