from sentence_transformers import SentenceTransformer, util
import torch

class EmbeddingService:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)

    def get_embeddings(self, texts: list):
        return self.model.encode(texts, convert_to_tensor=True)

    def get_similarity_score(self, embedding1, embedding2):
        return util.cos_sim(embedding1, embedding2).item()
