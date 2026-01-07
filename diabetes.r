library(neuralnet)
library(pROC)
library(e1071)
url <- "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
data <- read.csv(url, header=FALSE)
colnames(data) <- c("preg", "plas", "pres", "skin", "insu", "mass", "pedi", "age", "class")

# normalisation des données car PMC sensible à l'échelle des variables
maxs <- apply(data, 2, max)
mins <- apply(data, 2, min)
data_scaled <- as.data.frame(scale(data, center = mins, scale = maxs - mins))

train_idx <- sample(seq_len(nrow(data)), 0.7 * nrow(data))
train <- data_scaled[train_idx, ]
test <- data_scaled[-train_idx, ]

# Entraînement du Perceptron (2 couches cachées : 5 et 3 neurones) et d'un SVM
model_class <- neuralnet(class ~ ., data = train, hidden = c(7, 7, 5, 2), linear.output = FALSE) # linear.output = FALSE pour la classification
model_svm <- svm(as.factor(class) ~ ., data = train, kernel = "radial")

# eval
pred_nn <- predict(model_class, test)
pred_label_nn <- ifelse(pred_nn > 0.5, 1, 0)
pred_svm <- predict(model_svm, test)


# Matrice de confusion
conf_matrix <- table(Actual = test$class, Predicted = pred_label_nn)
# Extraction des valeurs (TP, TN, FP, FN)
TN <- conf_matrix[1,1]
FP <- conf_matrix[1,2]
FN <- conf_matrix[2,1]
TP <- conf_matrix[2,2]
print(conf_matrix)

accuracy  <- (TP + TN) / sum(conf_matrix) # bonnes prédictions sur total
precision <- TP / (TP + FP) # vrais positifs sur tous les positifs prédits


# Matrice de confusion SVM
conf_svm <- table(Actual = test$class, Predicted = pred_svm)
print("Matrice SVM :")
print(conf_svm)

TN_s <- conf_svm[1,1]
FP_s <- conf_svm[1,2]
FN_s <- conf_svm[2,1]
TP_s <- conf_svm[2,2]

acc_svm <- (TP_s + TN_s) / sum(conf_svm)
prec_svm <- TP_s / (TP_s + FP_s)

cat("Précision (Accuracy) PMC :", round(accuracy * 100, 2), "%\n")
cat("Précision (Positifs) PMC :", round(precision * 100, 2), "%\n")
cat("Précision (Accuracy) SVM :", round(acc_svm * 100, 2), "%\n")
cat("Précision (Positifs) SVM :", round(prec_svm * 100, 2), "%\n")
