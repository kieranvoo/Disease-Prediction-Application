from app.data_loader import DataLoader
from app.symptom_extraction import SymptomExtractor
from app.severity_score import SeverityScorer
from app.model import DiseasePredictor
from app.interface import App

def main():
    data_loader = DataLoader(data_dir="data")
    symptom_extractor = SymptomExtractor(data_loader, device=0)
    severity_scorer = SeverityScorer(data_loader)
    disease_predictor = DiseasePredictor(data_loader)

    print("Training models...")
    disease_predictor.train_and_tune_models()
    print("Models trained.")

    cli_app = App(symptom_extractor, severity_scorer, disease_predictor, data_loader)
    cli_app.run()

if __name__ == "__main__":
    main()
