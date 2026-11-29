# LangGraph RAG with Answer Verification

A Python practice project that answers questions using an OpenAI chat model and a local PDF. It uses LangGraph to decide whether to retrieve documents, filter relevant chunks, generate an answer, and review it.

## Features

- Loads a PDF with `PyPDFLoader`.
- Splits text into chunks of 600 characters with 150 characters of overlap.
- Creates OpenAI embeddings and stores them in an in-memory FAISS index.
- Retrieves up to four chunks for a search query.
- Checks document relevance before generating a document-based answer.
- Checks whether the answer is supported by the retrieved context (IsSUP).
- Checks whether the answer addresses the question (IsUSE).
- Can revise answers and rewrite retrieval queries, with configured retry limits.
- Prints the answer, source information, and execution details in the terminal.

General questions may take a direct-answer path without retrieval or the IsSUP/IsUSE checks. This is a learning project; model-based checks do not guarantee factual accuracy.

## Setup

1. Save the Python code as `rag.py` in your project folder, alongside `requirement.txt`.
2. Install the dependencies:

   ```bash
   python -m pip install -r requirement.txt
   ```

3. Create a `.env` file in the project folder:

   ```dotenv
   OPENAI_API_KEY=your_openai_api_key_here
   ```

4. Create a `documents` folder and place your PDF at:

   ```text
   documents/ML Book.pdf
   ```

   Alternatively, update the path passed to `PyPDFLoader`.

5. Set `ChatOpenAI(model=...)` to an OpenAI model available to your API account that supports structured output. The pasted code currently specifies `gpt-5.6-luna`.

Keep `.env` and private PDFs out of your GitHub repository.

## Required Corrections in the Pasted Code

The supplied code has inconsistent field names. Before using the retrieval and verification path:

- Rename `is_supported` to `issup` in both `State` and `IsSUPDecision`. The verification function, prompts, and routing currently use `issup`.
- Rename `is_useful` to `isuse` in `State`. The usefulness function and routing currently use `isuse`.
- Make `initial_state["retrieval_query"]` match the question, or set it to `""` so retrieval uses the original question. The sample currently pairs a machine-learning question with an unrelated refund-policy query.

These notes describe corrections; this README does not modify the Python code.

## Run

Run from the project folder so the relative PDF path resolves correctly:

```bash
python rag.py
```

If your Python file has another name, use that filename instead.

To ask a different question, edit `question` in `initial_state`. Keep `retrieval_query` empty or relevant to the same question.

## Configuration

| Setting | Current value |
| --- | --- |
| Embedding model | `text-embedding-3-large` |
| Retrieved chunks | `4` |
| Maximum answer revisions | `3` |
| Maximum query rewrites | `3` |
| Graph recursion limit | `80` |

The FAISS index is rebuilt when the script starts, so document embeddings are requested again on each run. OpenAI embedding and chat requests may incur API charges. The script does not currently provide a web interface or persistent conversation history.
