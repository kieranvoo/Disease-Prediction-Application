from sentence_transformers import SentenceTransformer, util

class SymptomMatcher:
    def __init__(self, known_symptoms, threshold=0.6):
        self.model = SentenceTransformer('all-mpnet-base-v2')
        self.known_symptoms = known_symptoms
        self.known_embeddings = self.model.encode(known_symptoms, convert_to_tensor=True)
        self.threshold = threshold

    def match(self, extracted_symptoms):
        matched = []
        extracted_embeddings = self.model.encode(extracted_symptoms, convert_to_tensor=True)
        
        for i, emb in enumerate(extracted_embeddings):
            cosine_scores = util.cos_sim(emb, self.known_embeddings)[0]
            max_score, max_idx = cosine_scores.max(0)

            print(f"Symptom '{extracted_symptoms[i]}' best match '{self.known_symptoms[max_idx]}' with score {max_score.item():.3f}")

            if max_score >= self.threshold:
                matched.append(self.known_symptoms[max_idx])
            elif max_score >= (self.threshold-0.3):
                inp = input("Are you experiencing this? [y/n]")
                if inp=="y":
                    matched.append(self.known_symptoms[max_idx])

        
        
        seen = set()
        matched_unique = []
        for s in matched:
            if s not in seen:
                matched_unique.append(s)
                seen.add(s)
        
        return matched_unique
