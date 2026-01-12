import re
import pandas as pd
import spacy
from transformers import pipeline
from app.symptom_matcher import SymptomMatcher

# Load SpaCy model once
nlp = spacy.load("en_core_web_sm")

def spacy_segment_text(text):
    doc = nlp(text)
    return [sent.text.strip().lower() for sent in doc.sents if sent.text.strip()]

def clean_and_split_biogpt_output(generated_text: str):
    cleaned_text = re.sub(r'[\"\']+', '', generated_text).lower()
    cleaned_text = re.sub(r'\bsqu\b', '', cleaned_text)

    if ':' in cleaned_text:
        symptom_part = cleaned_text.split(':', 1)[1].strip()
    else:
        symptom_part = cleaned_text.strip()
    symptom_part = symptom_part.rstrip(' .')

    raw_symptoms = [s.strip() for s in symptom_part.split(',') if s.strip()]

    if len(raw_symptoms) == 1 and raw_symptoms[0] == symptom_part:
        raw_symptoms = re.split(r'\band\b|;|\.|\n', symptom_part)
        raw_symptoms = [s.strip() for s in raw_symptoms if s.strip()]

    return raw_symptoms


class SymptomExtractor:
    def __init__(self, data_loader, device: int = -1):
        self.extractor = pipeline("text-generation", model="microsoft/BioGPT", device=device)
        self.known_symptoms = [s.lower() for s in data_loader.severity_df['Symptom'].unique()]
        self.matcher = SymptomMatcher(self.known_symptoms, threshold=0.6)

    def extract_symptoms(self, user_input: str) -> list:
        df = pd.read_csv("data/dataset.csv")
        allowed_symptoms = [s.lower() for s in df.iloc[:, 1:].stack().unique()]

        segments = spacy_segment_text(user_input)

        def clean_segment(text):
            text = text.lower().strip()
            return re.sub(
                r"\b(i have|i feel|i am|i’m|my|i got|having|i keep|i think|i’m having)\b",
                "",
                text
            ).strip()

        raw_found = []

        for segment in segments:
            cleaned = clean_segment(segment)
            if not cleaned:
                continue

            prompt = (
                "You are a medical assistant. "
                "Choose only symptoms from the provided list that are explicitly mentioned in the patient's text. "
                "Do not add or guess any symptoms.\n\n"
                f"Allowed symptoms list:\n{allowed_symptoms}\n\n"
                f"Patient text: \"{cleaned}\"\n\n"
                "Output only a comma-separated list of matching symptoms. "
                "If none match, output an empty list."
            )

            results = self.extractor(
                prompt,
                max_new_tokens=30,
                truncation=True
            )

            generated = results[0]["generated_text"]
            generated = generated.replace(prompt, "")      # remove echoed prompt
            generated = re.split(r"[.\n]", generated)[0].strip()

            print("--- BioGPT Output ---")
            print(generated)

            # Extract matches
            extracted = extract_matches(generated.lower(), allowed_symptoms)

            print("Extracted:", extracted)

            raw_found.extend(extracted)

        raw_found = list(dict.fromkeys(raw_found))

        print("\nFinal extracted symptoms:", raw_found)

        matched = self.matcher.match(raw_found)
        print("Matched:", matched)

        return matched
    
    

    def extract_symptoms(self, user_input: str) -> list:

        segments = spacy_segment_text(user_input)

        def clean_segment(text):
            text = text.lower().strip()
            text = re.sub(r"\b(i have|i feel|i am|i’m|my|i got|having|i keep)\b", "", text)
            return text.strip()
    
        raw_symptoms = []

        for segment in segments:
            cleaned = clean_segment(segment)
            if not cleaned:
                continue

            prompt = (
                f"Symptoms: {cleaned}\n"
                f"Extracted:"
            )

            results = self.extractor(
                prompt,
                max_new_tokens=20,
                truncation=True
            )

            generated_text = results[0]["generated_text"]

            
            generated_text = re.split(r"[.\n]", generated_text)[0].strip()

            print("BioGPT Output:", generated_text)


            print("\n--- DEBUG ---")
            print("Original Segment:", segment)
            print("Cleaned Segment:", cleaned)
            print("BioGPT Output:", generated_text)

            segment_symptoms = clean_and_split_biogpt_output(generated_text)

            invalid_words = [
                "can", "is", "are", "causes", "because",
                "means", "happens", "might", "could", "symptom",
            ]

            segment_symptoms = [
                s for s in segment_symptoms
                if 0 < len(s.split()) <= 3
                and not any(w in s for w in invalid_words)
            ]

            print("Parsed symptoms:", segment_symptoms)

            raw_symptoms.extend(segment_symptoms)

        raw_symptoms = list(dict.fromkeys(raw_symptoms))

        print("\nRaw extracted symptoms:", raw_symptoms)

        matched_symptoms = self.matcher.match(raw_symptoms)
        print("Matched symptoms:", matched_symptoms)

        if not matched_symptoms:
            print("Sorry, no symptoms could be extracted from your input.")

        return matched_symptoms
