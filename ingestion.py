from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct

qdrant_client = QdrantClient(url="http://localhost:6333")
embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

with open("data/apple_10k_2025.htm", "r", encoding="utf-8") as filing_file:
    raw_html = filing_file.read()

parsed_html = BeautifulSoup(raw_html, "html.parser")
filing_text = parsed_html.get_text(separator=" ")
part_one_index = filing_text.find("PART I")

section_start_positions = []
search_cursor = part_one_index
section_headings = []
all_spans = parsed_html.find_all("span")

# Bold spans starting with "Item" are the real section headings.
for span in all_spans:
    span_style = span.get("style")
    span_text = span.get_text()
    if span_style and "font-weight:700" in span_style and span_text.startswith("Item"):
        heading_text = span_text.strip()
        heading_position = filing_text.find(heading_text, search_cursor)
        if heading_position != -1:
            section_start_positions.append(heading_position)
            search_cursor = heading_position + len(heading_text)
            section_headings.append((heading_text, heading_position))

# Slice between consecutive headings, then sub-split each section into chunks.
section_chunks = []
for section_index in range(len(section_start_positions)):
    section_start = section_start_positions[section_index]
    section_end = (section_start_positions[section_index + 1]
                   if section_index + 1 < len(section_start_positions)
                   else len(filing_text))
    section_text = filing_text[section_start:section_end].strip()
    for piece in text_splitter.split_text(section_text):
        section_chunks.append({"section": section_headings[section_index][0], "text": piece})

chunk_vectors = embedding_model.encode(
    [chunk["text"] for chunk in section_chunks], show_progress_bar=True
)

if not qdrant_client.collection_exists(collection_name="demo"):
    qdrant_client.create_collection(
        collection_name="demo",
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )

qdrant_client.upsert(
    collection_name="demo",
    wait=True,
    points=[
        PointStruct(
            id=point_index,
            vector=vector.tolist(),
            payload={"section": chunk["section"], "text": chunk["text"]},
        )
        for point_index, (chunk, vector) in enumerate(zip(section_chunks, chunk_vectors))
    ],
)

print(qdrant_client.count(collection_name="demo"))