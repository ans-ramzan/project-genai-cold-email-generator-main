import csv
import chromadb
from chromadb.utils import embedding_functions

# Local embeddings (free, offline)
embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

# Create ChromaDB client
chroma_client = chromadb.Client()
collection = chroma_client.create_collection(
    name="portfolio",
    embedding_function=embedding_func
)

class Portfolio:
    def __init__(self):
        self.collection = collection

    def load_portfolio(self, csv_path="my_portfolio.csv"):
        """Load portfolio items from CSV into ChromaDB."""
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader, start=1):
                text = row.get("text", "")
                if not text.strip():
                    continue
                metadata = {k: v for k, v in row.items() if k != "text"}
                self.collection.add(
                    ids=[str(i)],  # Auto-generate ID
                    documents=[text],
                    metadatas=[metadata]
                )

    def query_links(self, skills, n_results=3):
        """Search for portfolio items matching given skills."""
        if not skills:
            return []
        query_text = ", ".join(skills)
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results
        )
        links = []
        for metadata in results.get("metadatas", [[]])[0]:
            if "link" in metadata:
                links.append(metadata["link"])
        return links



