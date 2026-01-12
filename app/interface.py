from tabulate import tabulate

class App:
    def __init__(self, symptom_extractor, severity_scorer, disease_predictor, data_loader):
        self.symptom_extractor = symptom_extractor
        self.severity_scorer = severity_scorer
        self.disease_predictor = disease_predictor
        self.data_loader = data_loader

    def run(self):
        print("Welcome to Disease Prediction CLI App!")
        while True:
            user_input = input("\nPlease describe your symptoms (or type 'exit' to quit):\n> ")

            if user_input.strip().lower() == 'exit':
                print("Goodbye!")
                break

            symptoms = self.symptom_extractor.extract_symptoms(user_input)
            if not symptoms:
                print("Sorry, no symptoms could be extracted from your input.")
                continue

            print("\nExtracted Symptoms:")
            print(tabulate([[s] for s in symptoms], headers=["Symptom"]))

            total_severity = self.severity_scorer.calculate_severity(symptoms)
            risk_level = self.severity_scorer.interpret_severity(total_severity)
            print(f"\nTotal severity score: {total_severity}")
            print(f"Overall severity level: {risk_level}")

            predictions = self.disease_predictor.predict(symptoms)
            first_model = next(iter(predictions))
            top_disease = predictions[first_model][0][0]

            print(f"\nThe most likely disease that you have is: {top_disease}")

            description = self.data_loader.get_disease_description(top_disease)
            precautions = self.data_loader.get_disease_precautions(top_disease)

            print("\nDisease Information:")
            print(f"{top_disease}: {description}")

            if precautions:
                print("\nPrecautions:")
                for i, p in enumerate(precautions, 1):
                    print(f"{i}. {p}")

            while True:
                see_eval = input("\nWould you like to see the evaluation? (yes/no):\n> ").strip().lower()

                if see_eval in ("yes", "y"):
                    print("\nDisease Predictions for All Models:")

                    for model_name, preds in predictions.items():
                        print(f"\nDisease Predictions (Model: {model_name}):")
                        print(tabulate(preds, headers=["Disease", "Probability"]))

                    #print("\nModel Performance Evaluation Metrics:")
                    #for model, metrics in self.disease_predictor.evaluation_metrics.items():
                        #print(f"\n{model}:")
                        #print(
                            #tabulate(
                               # [(k, f"{v:.2f}") for k, v in metrics.items()],
                               # headers=["Metric", "Score"]
                           # )
                     #   )
                    break

                elif see_eval in ("no", "n"):
                    break

                else:
                    print("Please enter 'yes' or 'no'.")

