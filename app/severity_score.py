class SeverityScorer:
    def __init__(self, data_loader):
        """
        Initialize with DataLoader to get symptom severities.
        """
        self.data_loader = data_loader

    def calculate_severity(self, symptoms: list) -> int:
        """
        Calculate the total severity score by summing severity weights of symptoms.
        """
        total_severity = 0
        for symptom in symptoms:
            severity = self.data_loader.get_symptom_severity(symptom)
            total_severity += severity
        return total_severity

    def interpret_severity(self, total_score: int) -> str:
        """
        Interpret the total severity score into risk levels.
        Adjust thresholds as needed.
        """
        if total_score <= 5:
            return "Low"
        elif total_score <= 10:
            return "Medium"
        else:
            return "High"


