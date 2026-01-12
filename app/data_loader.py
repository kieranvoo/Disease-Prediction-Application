import pandas as pd
from pathlib import Path
from typing import List

class DataLoader:
    SYNONYM_MAP = {
        # to remove
        'FEVER': 'FEVER', 

    }
    
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.disease_df = pd.read_csv(self.data_dir / "dataset.csv")
        self.severity_df = pd.read_csv(self.data_dir / "Symptom-severity.csv")
        self.description_df = pd.read_csv(self.data_dir / "symptom_Description.csv")
        self.precaution_df = pd.read_csv(self.data_dir / "symptom_precaution.csv")

        self._clean_and_normalize_data()

    def _clean_and_normalize_data(self):
        def clean_value(val):
            if pd.isna(val):
                return val
            val = str(val).upper().strip()
            return self.SYNONYM_MAP.get(val, val)
        
        symptom_cols = self.disease_df.columns[1:]
        for col in symptom_cols:
            self.disease_df[col] = self.disease_df[col].apply(clean_value)

        self.severity_df['Symptom'] = self.severity_df['Symptom'].apply(lambda x: clean_value(x))
        self.description_df['Disease'] = self.description_df['Disease'].str.upper().str.strip()
        self.precaution_df['Disease'] = self.precaution_df['Disease'].str.upper().str.strip()

    def get_symptom_severity(self, symptom: str) -> int:
        symptom = symptom.upper().strip()
        symptom = self.SYNONYM_MAP.get(symptom, symptom)
        result = self.severity_df[self.severity_df['Symptom'] == symptom]
        if not result.empty:
            return int(result['weight'].values[0])
        return 1

    def get_disease_description(self, disease: str) -> str:
        disease = disease.upper().strip()
        result = self.description_df[self.description_df['Disease'] == disease]
        if not result.empty:
            return result['Description'].values[0]
        return "No description found."

    def get_disease_precautions(self, disease: str) -> List[str]:
        disease = disease.upper().strip()
        result = self.precaution_df[self.precaution_df['Disease'] == disease]
        if not result.empty:
            precautions = []
            for i in range(1, 5):
                col = f'Precaution_{i}'
                if col in result.columns and pd.notna(result[col].values[0]):
                    precautions.append(str(result[col].values[0]))
            return precautions
        return []
