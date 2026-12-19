"""Step 1: connect to Qdrant, store 4 tiny vectors, and search them."""

import os

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

load_dotenv()
client = QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"])

NAME = "hello_qdrant"

# Start clean, so running this twice gives the same result.
if client.collection_exists(NAME):
    client.delete_collection(NAME)

# A collection is like a table. Every vector in this one has 3 numbers.
client.create_collection(
    NAME,
    vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE),
)
# Qdrant Cloud needs an index on any payload field we filter by.
client.create_payload_index(NAME, "page", models.PayloadSchemaType.INTEGER, wait=True)

# Made-up vectors: [money, animals, weather]. Later, BGE-M3 will create the real ones.
pages = [
    ("Company revenue grew", [0.9, 0.1, 0.0], 1),
    ("Profit and loss table", [0.8, 0.0, 0.2], 2),
    ("Cats and dogs", [0.0, 1.0, 0.1], 3),
    ("Rain in Frankfurt", [0.1, 0.0, 0.9], 4),
]
client.upsert(
    NAME,
    points=[
        models.PointStruct(id=i, vector=vector, payload={"text": text, "page": page})
        for i, (text, vector, page) in enumerate(pages)
    ],
    wait=True,
)


def search(title, query_filter=None):
    print(f"\n{title}")
    hits = client.query_points(NAME, query=[1.0, 0.0, 0.0], query_filter=query_filter, limit=3).points
    for rank, hit in enumerate(hits, start=1):
        print(f"  {rank}. score={hit.score:.3f}  page={hit.payload['page']}  {hit.payload['text']}")


print("Stored vectors:", client.count(NAME).count)
search("Search for 'money':")
search(
    "Same search, but only on page 2:",
    models.Filter(must=[models.FieldCondition(key="page", match=models.MatchValue(value=2))]),
)