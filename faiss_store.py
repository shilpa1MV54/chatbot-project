import faiss, pickle, numpy as np
from sentence_transformers import SentenceTransformer


class FaissStore:
def __init__(self, db_path='db'):
self.index = faiss.read_index(f'{db_path}/index.faiss')
with open(f'{db_path}/metadatas.pkl', 'rb') as f:
data = pickle.load(f)
self.texts = data['texts']
self.metadatas = data['metadatas']
self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')


def search(self, query, k=5):
qvec = self.model.encode([query], convert_to_numpy=True)
D, I = self.index.search(qvec, k)
results = []
for idx in I[0]:
results.append({'text': self.texts[idx], 'metadata': self.metadatas[idx]})
return results