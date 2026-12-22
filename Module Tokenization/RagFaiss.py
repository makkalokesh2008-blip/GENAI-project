from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

documents = [
    "The Eiffel Tower is located in Paris.",
    "The Great Wall of China is a historic fortification.",
    "The Pyramids of Giza are ancient monuments in Egypt.",
    "The Indian Ocean is the third-largest ocean in the world.",
    "India is known for its diverse culture and heritage."
]

model = SentenceTransformer('all-MiniLM-L6-v2')

document_embeddings = np.array(model.encode(documents)).astype('float32')
dimensions = document_embeddings.shape[1]

index = faiss.IndexFlatL2(dimensions)
index.add(document_embeddings)

query = "say some words about india"
query_embedding = np.array(model.encode([query])).astype('float32')

distances, indices = index.search(query_embedding, k=2)

retrieved_documents = [documents[i] for i in indices[0]]

print("Query:", query)
print("Retrieved Documents:", retrieved_documents)
print("Distances:", distances[0])
print("Answer:", "Need to give to ai for further processing and answer generation")