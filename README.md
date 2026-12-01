# Faster Self-RAG

- `SELF-RAG.py` answers from a PDF.
- `SELF-RAG-WEB.py` adds Tavily for web questions and imports the same PDF workflow. Keep the two files together.

## Run locally

1. In PyCharm, select a fresh Python 3.12 interpreter so these dependencies do not change your other projects.
2. From this folder, use that interpreter to run:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Put the book at `documents/ML Book.pdf`, or pass `--pdf "D:\path\to\your.pdf"`. Create a `.env` beside the scripts:

   ```dotenv
   OPENAI_API_KEY=your_openai_key
   # Required only when searching the web:
   TAVILY_API_KEY=your_tavily_key
   ```

4. Run:

   ```powershell
   python self_rag.py --index-only
   python self_rag.py "Who is the author of the book?" --stats
   python self_rag_web.py "What are the latest news about machine learning?" --stats
   ```

You can also press **Run** in PyCharm without arguments. The PDF script runs the author question; the web script runs the news question.

## How it controls cost

| Request | Usual provider work after building the index |
| --- | --- |
| Book author, ISBN, or other title-page detail | One answer call if the opening pages are enough; no query embedding on this path |
| Normal PDF question | One query embedding and one answer call |
| PDF question without enough evidence | At most one additional answer call, only if broader retrieval finds different evidence; the query embedding is reused |
| Web question | One Tavily basic search and one answer call if there are usable results; no PDF embedding |
| `--verify` | One extra model call on a grounded answer; if it fails, the script returns no answer |

The initial PDF build embeds all chunks in batches. Later runs reuse vectors stored in `documents/.rag_cache/` (or `.rag_cache/` next to the selected PDF). Changing the PDF, embedding model, or chunk settings builds a new cache. The default embedding is `text-embedding-3-small`; set `RAG_EMBEDDING_MODEL=text-embedding-3-large` in `.env` to compare with the previous model. Keep `.env` and private documents and caches out of Git.

The normal answer call decides whether the evidence is sufficient and provides quotes. Python checks that each quote is present in the cited source. This detects fabricated quotes or source IDs; it does not prove every claim is supported. Use `--verify` when that extra review is worth its cost.

## Routing and measurement

- `auto` keeps explicit book questions on the PDF. It routes common freshness cues such as “latest news” to the web in the web runner. It does not send failed PDF questions to Tavily.
- Use `--source pdf` or `--source web` if auto selection misses your intent. Use `--source general` for an answer from the model's general knowledge, without retrieval.
- `--stats` reports elapsed time, chat calls, query embeddings, web searches, and model-reported chat tokens. It also shows whether the PDF index was built or cached. Chat token counts exclude embedding tokens and Tavily credits.
- Before serving real users, measure answer quality, abstentions, latency, and actual provider usage on your own questions. Run both entry points against your real PDF and keys. For an API service, create one `Rag` instance per worker, warm the index on startup, and expose only the answer, citations, and status from `Rag.ask()`. The full graph state also contains retrieval context.
