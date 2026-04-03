# ==============================================
# DEVOIR LIBRE : TITANIC SURVIVAL
# Analyse, nettoyage et préparation des données
# ==============================================

# -------------------------------------------------
# 1. CHARGEMENT ET PREMIÈRE OBSERVATION DES DONNÉES
# -------------------------------------------------

# Importation des bibliothèques nécessaires
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split

# 1.1 - Lecture du fichier CSV
# Le fichier est au format CSV avec des virgules comme séparateur
# On utilise pandas.read_csv() pour charger les données
# Attention : le fichier fourni n'a pas d'en-tête, donc on ajoute les noms des colonnes
# D'après la structure du fichier, les colonnes sont :
# PassengerId, Survived, Pclass, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked

col_names = ['PassengerId', 'Survived', 'Pclass', 'Name', 'Sex', 'Age', 'SibSp', 'Parch', 'Ticket', 'Fare', 'Cabin', 'Embarked']
titanic = pd.read_csv('titanic_survival.csv', names=col_names, header=None)

# Affichage des premières lignes pour observer la structure
print("=== 1.1 - Premières lignes du dataset ===")
print(titanic.head())
print("\n")

# 1.2 - Taille du dataset, caractéristiques et variable cible
print("=== 1.2 - Informations sur le dataset ===")
print(f"Taille du dataset : {titanic.shape[0]} lignes et {titanic.shape[1]} colonnes")
print(f"\nCaractéristiques (variables indépendantes) :")
print([col for col in titanic.columns if col != 'Survived'])
print(f"\nVariable cible : Survived (0 = Non survécu, 1 = Survécu)")
print(f"\nTypes de données :")
print(titanic.dtypes)
print(f"\nPrésence de données manquantes :")
print(titanic.isnull().sum())
print("\n")

# 1.3 - Compter les valeurs manquantes dans la colonne Age
print("=== 1.3 - Valeurs manquantes dans la colonne Age ===")
age = titanic['Age']  # Assigner la colonne Age à une variable
missing_age_series = pd.isnull(age)  # Série de booléens True pour les valeurs manquantes
missing_age_values = age[missing_age_series]  # Sélection des valeurs manquantes
missing_age_count = len(missing_age_values)  # Nombre de valeurs manquantes
print(f"Nombre de valeurs manquantes dans Age : {missing_age_count}")
print("\n")

# 1.4 - Compter les valeurs manquantes dans la colonne Cabin avec isnull().sum()
print("=== 1.4 - Valeurs manquantes dans la colonne Cabin ===")
missing_cabin_count = titanic['Cabin'].isnull().sum()
print(f"Nombre de valeurs manquantes dans Cabin : {missing_cabin_count}")
print("\n")

# 1.5 - Compter les valeurs manquantes pour chaque colonne
print("=== 1.5 - Valeurs manquantes par colonne ===")
missing_values_per_column = titanic.isnull().sum()
print(missing_values_per_column)
print("\n")

# 1.6 - Discussion sur l'importance de gérer les données manquantes
print("=== 1.6 - Importance de gérer les données manquantes ===")
print("""
Les données manquantes peuvent :
- Réduire la taille de l'échantillon si on les supprime
- Introduire des biais si elles ne sont pas aléatoires
- Empêcher certains algorithmes de fonctionner
Moyens de les gérer :
- Suppression des lignes (si peu de valeurs manquantes)
- Suppression des colonnes (si trop de valeurs manquantes)
- Imputation (remplacement par moyenne, médiane, mode, ou valeur prédite)
""")
print("\n")

# -------------------------------------------------
# 2. GESTION DES VARIABLES MANQUANTES
# -------------------------------------------------

print("=== 2.1 - Suppression des lignes avec valeurs manquantes dans Embarked ===")
print(f"Taille avant suppression : {titanic.shape}")
titanic_cleaned = titanic.dropna(subset=['Embarked'])
print(f"Taille après suppression des lignes avec Embarked manquant : {titanic_cleaned.shape}")
print("\n")

print("=== 2.2 - Suppression de la colonne Cabin ===")
print(f"Colonnes avant suppression : {titanic_cleaned.columns.tolist()}")
titanic_cleaned = titanic_cleaned.drop(columns=['Cabin'])
print(f"Colonnes après suppression : {titanic_cleaned.columns.tolist()}")
print("\n")

print("=== 2.3 - Imputation des valeurs manquantes ===")
# Imputation numérique : remplacer les NaN de Age par la moyenne
mean_age = titanic_cleaned['Age'].mean()
print(f"Moyenne des âges : {mean_age:.2f}")
titanic_cleaned['Age'] = titanic_cleaned['Age'].fillna(mean_age)

# Imputation catégorique : remplacer les NaN de Embarked par le mode (valeur la plus fréquente)
mode_embarked = titanic_cleaned['Embarked'].mode()[0]
print(f"Mode de Embarked : {mode_embarked}")
titanic_cleaned['Embarked'] = titanic_cleaned['Embarked'].fillna(mode_embarked)

print("Vérification des valeurs manquantes après imputation :")
print(titanic_cleaned.isnull().sum())
print("\n")

# -------------------------------------------------
# 3. GESTION DES VARIABLES CATÉGORIQUES
# -------------------------------------------------

print("=== 3.1 - Encodage de la variable Embarked (indépendante) ===")
# OneHotEncoder pour Embarked (variable indépendante)
# Création de variables dummy (une colonne par modalité)
embarked_dummies = pd.get_dummies(titanic_cleaned['Embarked'], prefix='Embarked')
titanic_encoded = pd.concat([titanic_cleaned, embarked_dummies], axis=1)
print("Après OneHotEncoder pour Embarked :")
print(titanic_encoded[['Embarked', 'Embarked_C', 'Embarked_Q', 'Embarked_S']].head())
print("\n")

print("=== 3.2 - Encodage de la variable Sex (dépendante) ===")
# LabelEncoder pour Sex (car c'est une variable binaire)
label_encoder = LabelEncoder()
titanic_encoded['Sex_encoded'] = label_encoder.fit_transform(titanic_encoded['Sex'])
print("Après LabelEncoder pour Sex :")
print(titanic_encoded[['Sex', 'Sex_encoded']].head())
print("Mapping : 0 = female, 1 = male")
print("\n")

# -------------------------------------------------
# 4. SÉLECTION DES CARACTÉRISTIQUES
# -------------------------------------------------

print("=== 4.1 - Sélection des colonnes importantes ===")
# Sélection des colonnes : pclass, sex, age, fare, survived
# On utilise la version encodée de Sex
selected_columns = ['Pclass', 'Sex_encoded', 'Age', 'Fare', 'Survived']
titanic_selected = titanic_encoded[selected_columns].copy()
print(f"Colonnes sélectionnées : {titanic_selected.columns.tolist()}")
print(titanic_selected.head())
print("\n")

print("=== 4.2 - Comment identifier les caractéristiques importantes ===")
print("""
Critères et méthodes pour identifier les caractéristiques importantes :
1. Corrélation avec la variable cible (coefficient de Pearson)
2. Importance des caractéristiques dans les arbres de décision (Random Forest, XGBoost)
3. Sélection univariée (chi-2, ANOVA)
4. Élimination récursive de caractéristiques (RFE)
5. Régularisation L1 (Lasso) qui réduit certains coefficients à zéro
6. Connaissance métier (expertise du domaine)
""")
print("\n")

print("=== 4.3 - Vérification finale des données ===")
print("Valeurs manquantes :")
print(titanic_selected.isnull().sum())
print("\nVariables catégoriques restantes : aucune (toutes encodées)")
print(titanic_selected.dtypes)
print("\n")

# -------------------------------------------------
# 5. DIVISION DE L'ENSEMBLE DE DONNÉES
# -------------------------------------------------

print("=== 5.1 - Division en ensemble d'entraînement et de test ===")
# Séparation des caractéristiques (X) et de la variable cible (y)
X = titanic_selected.drop('Survived', axis=1)  # Caractéristiques
y = titanic_selected['Survived']  # Variable cible

# Division : 80% entraînement, 20% test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

print("Division effectuée avec test_size=0.2 et random_state=0")
print("\n")

print("=== 5.2 - Taille des sous-ensembles ===")
print(f"X_train : {X_train.shape} (lignes, colonnes)")
print(f"X_test : {X_test.shape}")
print(f"y_train : {y_train.shape}")
print(f"y_test : {y_test.shape}")
print("\n")

print("=== 5.3 - Intérêt de diviser les données ===")
print("""
L'intérêt principal de diviser les données entre Training set et Test set est d'évaluer
la capacité de généralisation du modèle sur des données qu'il n'a jamais vues.

Cela permet d'éviter :
- Le surapprentissage (overfitting) : le modèle mémorise les données d'entraînement
  mais échoue sur de nouvelles données
- L'évaluation biaisée des performances

Sans cette division, on ne saurait pas si le modèle est réellement prédictif
ou s'il a simplement appris par cœur les données.
""")
print("\n")

# -------------------------------------------------
# 6. FEATURE SCALING (NORMALISATION)
# -------------------------------------------------

print("=== 6.1 - Normalisation des caractéristiques ===")
print("Avant normalisation - Aperçu des données :")
print(X_train.head())
print(f"\nStatistiques avant normalisation :")
print(f"Age - min: {X_train['Age'].min():.2f}, max: {X_train['Age'].max():.2f}, mean: {X_train['Age'].mean():.2f}")
print(f"Fare - min: {X_train['Fare'].min():.2f}, max: {X_train['Fare'].max():.2f}, mean: {X_train['Fare'].mean():.2f}")
print("\n")

# StandardScaler : centre et réduit (moyenne=0, écart-type=1)
scaler_standard = StandardScaler()
X_train_standard = scaler_standard.fit_transform(X_train)
X_test_standard = scaler_standard.transform(X_test)

# MinMaxScaler : met les valeurs entre 0 et 1
scaler_minmax = MinMaxScaler()
X_train_minmax = scaler_minmax.fit_transform(X_train)
X_test_minmax = scaler_minmax.transform(X_test)

print("Après StandardScaler (moyenne=0, écart-type=1) :")
print(f"Age - mean: {X_train_standard[:, X_train.columns.get_loc('Age')].mean():.2f}, std: {X_train_standard[:, X_train.columns.get_loc('Age')].std():.2f}")
print(f"Age - min: {X_train_standard[:, X_train.columns.get_loc('Age')].min():.2f}, max: {X_train_standard[:, X_train.columns.get_loc('Age')].max():.2f}")
print(f"Fare - mean: {X_train_standard[:, X_train.columns.get_loc('Fare')].mean():.2f}, std: {X_train_standard[:, X_train.columns.get_loc('Fare')].std():.2f}")
print("\n")

print("Après MinMaxScaler (valeurs entre 0 et 1) :")
print(f"Age - min: {X_train_minmax[:, X_train.columns.get_loc('Age')].min():.2f}, max: {X_train_minmax[:, X_train.columns.get_loc('Age')].max():.2f}")
print(f"Fare - min: {X_train_minmax[:, X_train.columns.get_loc('Fare')].min():.2f}, max: {X_train_minmax[:, X_train.columns.get_loc('Fare')].max():.2f}")
print("\n")

print("=== COMMENTAIRES SUR LES DEUX MÉTHODES DE NORMALISATION ===")
print("""
1. StandardScaler (Z-score normalisation) :
   - Transforme les données pour qu'elles aient une moyenne = 0 et un écart-type = 1
   - Les valeurs ne sont pas bornées (peuvent être négatives ou >1)
   - Préserve la forme de la distribution (normalise mais ne change pas les outliers)
   - Recommandé pour les algorithmes qui supposent des données normalement distribuées
     (régression linéaire, SVM, PCA, réseaux de neurones)

2. MinMaxScaler (normalisation) :
   - Transforme les données pour qu'elles soient comprises entre 0 et 1 (ou autre intervalle)
   - Toutes les valeurs sont bornées
   - Plus sensible aux outliers (une valeur extrême peut comprimer le reste des données)
   - Recommandé pour les algorithmes qui n'ont pas d'hypothèse sur la distribution
     (k-Plus Proches Voisins, réseaux de neurones avec sigmoïde)

Différences observées dans notre dataset :
- StandardScaler : Age peut devenir négatif, Fare peut dépasser 1
- MinMaxScaler : toutes les valeurs sont strictement entre 0 et 1
- Pour Age (distribution relativement normale), les deux méthodes fonctionnent
- Pour Fare (distribution asymétrique avec outliers), StandardScaler préserve mieux
  la structure des données tandis que MinMaxScaler peut comprimer l'information
