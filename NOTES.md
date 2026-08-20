# SEC Copilot — Learning Notes

## Parsing (BeautifulSoup)
- What it does: takes the raw HTML (tags + text) and strips the tags out, leaving the readable text. It does NOT clean or filter, it just removes markup. All the text comes back, boilerplate and all, in document order.
- Why HTML not PDF: For now we're using HTML for parsing because HTML already has built in tags and semantic structures while PDFs are purely visually static data formats.
- We used BeautifulSoup: Because it's a good Python library for extracting HTML and XML files (https://beautiful-soup-4.readthedocs.io/en/latest/#)
## Cleaning
- I stumbled upon two problems while working on the Parsing phase. 
- Problem 1: XBRL junk block at the top → the extracted data had a giant wall XBRL junk and machine-tags at the top that is not humanly readable, we solved this by using text.find("PART I") to slice the text from top.
- Problem 2: The second problem was a spacing problem, a lot of the text was fused together due to the HTML not putting a space between each different seperate block elements (structural tags), we solved this by adding a seperator: text = soup.get_text(separator=" ")
- Note: .find("PART I") is brittle, it grabs the first match, which could be the table of contents on another filing.

Section detection: filtered 3,335 spans → bold (font-weight:700) → startswith("Item") → 23 clean headings. Used the HTML's structure (bold tags) instead of searching flattened text, because get_text() throws away the tag info that distinguishes headings from prose cross-references. Lesson: extract structure before flattening.

We tried two different approaches to find section headings. The first searched the flattened text string with .find("Item ") and gave 42 hits with false positives. The second searched the soup for bold spans and gave 23 clean ones.

Section sizes ranged 43 → 68,051 chars (~1,500x). Section-level chunking gives coherence + metadata but oversized sections (Item 1A, Item 8) recreate the blurry-average problem → need level-two sub-splitting with inherited metadata.

Overlap = consecutive chunks share a bit of text at their edges, so a sentence or idea that falls across a chunk boundary still appears intact in at least one chunk — preventing boundary-severed meaning from becoming unretrievable.

Zero overlap → with no overlap, any sentence or idea that happens to land on a chunk boundary gets split across two chunks, so it appears complete in neither — and becomes hard to retrieve because neither chunk embeds the full thought. Not quite "data loss" (the text still exists, in halves) — more like severed context: the meaning is broken across the seam. 

Huge overlap → redundancy / bloat. With huge overlap, consecutive chunks are near-duplicates — the same sentences repeated across many chunks. Two concrete downsides: (a) storage/compute bloat: you embed and store the same text many times over, inflating index size and cost; (b) retrieval pollution: your top-k comes back as near-identical chunks instead of distinct information, wasting retrieval slots.
  
Two-level section-aware chunking: (1) split on bold "Item" headings → 23 sections; (2) ran each through RecursiveCharacterTextSplitter (size 1000, overlap 150) → 248 chunks, each a dict {section, text}. Chose the standard recursive splitter over custom sub-heading detection — measured tradeoff: robust across all section types (prose, tables, risk lists) vs. fragile per-section logic, for marginal semantic gain. Metadata (parent section) inherited by every piece → enables filtering + citations.

Embedding: used local sentence-transformers all-MiniLM-L6-v2 (chosen for data-control/privacy in finance, reproducibility, free at scale). Each chunk → 384-dim vector. Verified with cosine similarity: self=1.0, related-but-different sentences=0.38. 248 chunks → (248, 384) array. Vectors + metadata (same order) ready for Qdrant.

## Qdrant storage
- Point = id + vector + payload. Vector is what you search by;
  payload (section + text) rides along so search returns the actual chunk.
- Collection config: size=384 (dictated by MiniLM's output dimension —
  must match or Qdrant rejects the vectors), distance=COSINE (direction, not length).
- Ran Qdrant in Docker: -p maps the port so Python can reach the container;
  -v volume mount persists vectors when the container stops.
- Chose local Docker over Qdrant Cloud: dataset is small, no managed infra needed.
  Swappable to cloud via one config line when scale/availability demands it.
- wait=True on upsert: blocks until data is persisted+indexed, so the count check is accurate.
- Known weakness: id=i (list index) is not idempotent — re-chunking shifts
  indices and silently overwrites/orphans points. Fix = content-hash IDs.

## Retrieval
- retrieve(question): embed query with the SAME model as the chunks
  (must share a vector space or similarity is meaningless) → query_points → return payloads.
- .tolist() on the query vector: Qdrant needs plain Python lists, not NumPy arrays.
- query_points returns a response object; the hits are on .points.

## File structure (ingest vs. serve)
- Split by LIFETIME, not by position in the file:
  ingest.py = runs once (parse→chunk→embed→upsert); vector.py = per query (retrieve only).
- Two files are two independent programs — nothing flows between them.
  Each defines its own client and model. Test: "if I ran ONLY this file, would it work?"
- Before the split, importing vector.py re-embedded all 248 chunks on every run.

## The RAG loop (Phase 0 complete)
- retrieve() → format chunks into a labeled context string → inject into prompt → LLM answers.
- Grounding instruction ("answer ONLY from context, say so if absent") + section labels
  in the context are what make citation possible.
- Prompt structure matters: context jammed against instructions with no separator
  caused a 3B model to report "not mentioned" even with the evidence present.
- Debugging lesson: inline expressions can't be inspected. Assign to a named
  variable so you can print it. Print at the stage boundary to find where it breaks.

## Measured weaknesses (motivate later phases)
- All 5 retrieved chunks came from Item 1A — it's 68k of ~200k chars, so it's
  structurally over-represented in results.
- Only ~1 of 5 chunks was actually on-topic; the rest were "risk-adjacent" but wrong.
  This is the dense-only precision problem → motivates hybrid search + reranking.
- Chunks still contain page-footer noise ("Apple Inc. | 2025 Form 10-K | 8").

## Interview Questions:
- "What does your parsing step output?"
Readable text with tags stripped — Cleaning is a separate stage.
- "Why not embed the entire 100,000-word filing as one single vector? What goes wrong?"
One embedding for a whole filing is an average of every topic in it, so specific meaning gets washed out. You can't match a sharp, specific question against a blurry, averaged document-vector. Chunking gives each section its own sharp embedding, so a specific question can match the specific chunk that answers it.
- Extreme A — chunks too BIG. Say you chunk into giant 20,000-word pieces. What's the downside of chunks that are too big?
Too big → blurry embedding, imprecise matching (drifts toward document-average).
- Extreme B — chunks too SMALL. Now the opposite. Say you chunk into tiny 5-word pieces — or you cut so aggressively that a single sentence gets split across two chunks. What's the downside of chunks that are too small?
Too small → severed context (chunk can't stand alone) and weak embeddings (too little to represent).
The art of chunking is finding the size that's small enough to be sharp, big enough to be self-contained.
- Why does that spacing fix matter specifically for the section-aware chunking we're about to do?
Section-aware chunking finds and cuts on heading markers ("Item 1A", "Risk Factors"). The cleaning fix un-glued those headings from the surrounding text — so now they're detectable boundaries instead of buried inside fused blobs. Cleaning enabled the chunking strategy.
- Why did the soup approach work when the text approach didn't? What did soup have that text didn't?
Soup still had the HTML tags and their style attributes, so I could filter for bold (font-weight:700) — the signal that distinguishes a real heading from a prose cross-reference. text is flattened characters; get_text() had already thrown that structure away, so no filter could recover it. Lesson: extract structure before flattening.
- Why did you choose a local embedding model over a hosted network?
I chose a local embedding model mainly for data control — financial and legal filings are often confidential and can't leave our infrastructure, which rules out third-party APIs in a real deployment. It's also free at scale and version-pinned for reproducibility. If the data were non-sensitive and I lacked GPU hardware, I'd switch to a hosted API for simplicity and speed
*Domain awareness: Finance data is often confidential, so both prototype and production favor local/self-hosted embeddings. That's why I used local sentence-transformers rather than a hosted API.
*Benchmark literacy: Mentioning MTEB (the standard embedding benchmark) as how you'd choose a model signals you evaluate rather than cargo-cult.
- "Why use Qdrant instead of a normal python list?"
A plain list forces brute-force similarity against every vector on every query — fine for 248, impossible at 1.2M. A vector database uses an ANN index (e.g. HNSW) to search huge collections in milliseconds, and it persists vectors to disk, stores payload/metadata, and supports filtered search and updates. It's the difference between a prototype and something that scales.
