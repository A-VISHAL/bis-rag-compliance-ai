# BIS Standards RAG (Free Stack)

This project builds a complete BIS standards recommendation system using:
- `pdfplumber` for PDF parsing
- `sentence-transformers` + `chromadb` for semantic retrieval
- `rank_bm25` for keyword retrieval (hybrid search)
- `CrossEncoder` reranking
- `Groq` (Llama 3.3 70B) for answer generation
- `Streamlit` UI

## 1) Setup

### Windows PowerShell

```powershell
python -m venv bis_env
.\bis_env\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Linux / macOS

```bash
python -m venv bis_env
source bis_env/bin/activate
pip install -r requirements.txt
```

Set your Groq key (optional for `inference.py`, required for natural-language answer generation):

```bash
export GROQ_API_KEY="gsk_your_key_here"
```

PowerShell:

```powershell
$env:GROQ_API_KEY="gsk_your_key_here"
```

## 2) Put the PDF in data/

Expected path:
- `data/dataset.pdf`

## 3) Parse the PDF

```bash
python src/parse_pdf.py --input data/dataset.pdf --output data/standards_parsed.json
```

If parsed count is unexpectedly low/high, adjust regexes in `src/parse_pdf.py` based on actual page format.

## 4) Ingest into Chroma

```bash
python src/ingest.py --input data/standards_parsed.json --chroma-path ./chroma_db --collection bis_standards --reset
```

## 5) Run judge-compatible inference

```bash
python inference.py --input data/public_test_set.json --output data/my_results.json
```

Output schema includes:
- `id`
- `retrieved_standards`
- `latency_seconds`

## 6) Evaluate (if eval script is provided)

```bash
python data/eval_script.py --results data/my_results.json
```

## 7) Launch UI

```bash
streamlit run src/app.py
```

## Project Structure

```text
.
├── inference.py
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── app.py
│   ├── chunker.py
│   ├── ingest.py
│   ├── parse_pdf.py
│   └── rag_pipeline.py
└── data/
```

## Notes

- For best retrieval quality, keep parser output clean (correct standard boundaries and titles).
- `inference.py` uses retrieval only (`include_answer=False`) so it runs even without `GROQ_API_KEY`.
- Streamlit answer generation uses Groq when the key is available.
