import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

class DiseasePredictor:
    def __init__(self, data_loader):
        self.data_loader = data_loader
        self.symptom_list = []    
        self.label_encoder = LabelEncoder()
        self.models = {}           
        self.evaluation_metrics = {} 

    def _prepare_features_and_labels(self) -> Tuple[np.ndarray, np.ndarray]:
        """Load data and convert symptoms into severity-weighted feature matrix X and label array y"""

        df = self.data_loader.disease_df
        symptom_cols = df.columns[1:]

       
        all_symptoms = set()
        for col in symptom_cols:
            all_symptoms.update(df[col].dropna().str.lower())
        self.symptom_list = sorted(list(all_symptoms))

        X = []
        y = []

        for _, row in df.iterrows():
            symptoms_present = set(row[1:].dropna().str.lower())
            features = []
            for symptom in self.symptom_list:
                if symptom in symptoms_present:
                    severity = self.data_loader.get_symptom_severity(symptom)
                    features.append(severity)  
                else:
                    features.append(0)        
            X.append(features)
            y.append(row[0])

        X = np.array(X)
        y = np.array(y)
        return X, y

    def train_and_tune_models(self):
        """Train Random Forest, Decision Tree, and Naive Bayes classifiers with hyperparameter tuning and evaluate models"""

        X, y = self._prepare_features_and_labels()
        y_encoded = self.label_encoder.fit_transform(y)

        X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.3, random_state=123456789,stratify=y_encoded)

       
        param_grids = {
            "Random Forest": {
                'n_estimators': [50, 100],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5]
            },
            "Decision Tree": {
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5]
            },
            "Naive Bayes": {
                'alpha': [0.5, 1.0]
            }
        }

      
        base_models = {
            "Random Forest": RandomForestClassifier(random_state=42),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Naive Bayes": MultinomialNB()
        }

        self.models = {}
        self.evaluation_metrics = {}

        # GRIDSEARCHCV to improve accuracyfor each model
        for name, model in base_models.items():
            print(f"Training and tuning {name}...")
            grid_search = GridSearchCV(
                estimator=model,
                param_grid=param_grids[name],
                cv=3,
                n_jobs=-1,
                verbose=1
            )
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
            self.models[name] = best_model

         
            y_pred = best_model.predict(X_test)

            metrics = {
                'Accuracy': accuracy_score(y_test, y_pred),
                'Precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
                'Recall': recall_score(y_test, y_pred, average='weighted'),
                'F1-Score': f1_score(y_test, y_pred, average='weighted')
            }
            self.evaluation_metrics[name] = metrics

            print(f"{name} best params: {grid_search.best_params_}")
            print(f"{name} evaluation metrics: {metrics}")

    def predict(self, symptoms: List[str]) -> Dict[str, List[Tuple[str, float]]]:
        """Predict diseases with probabilities for each model given symptoms list"""

       
        features = []
        for symptom in self.symptom_list:
            if symptom in symptoms:
                severity = self.data_loader.get_symptom_severity(symptom)
                features.append(severity)
            else:
                features.append(0)

        features = np.array(features).reshape(1, -1)

        predictions = {}
        for name, model in self.models.items():
            proba = model.predict_proba(features)[0]
            classes = self.label_encoder.inverse_transform(range(len(proba)))
            preds = sorted(zip(classes, proba), key=lambda x: x[1], reverse=True)[:3]
            predictions[name] = preds

        return predictions

