"""Deterministic retrieval eval harness (P2).

A fixed mini-corpus + fixed Q&A set with known gold sources. Scores
citation recall@3 through the real RAGOrchestrator (BM25+vector hybrid,
offline FastFeature embeddings, MockLLM). A regression in chunking,
embedding, BM25, or RRF fusion drops the score and fails this test —
instead of silently degrading RAG quality.
"""

import tempfile
from pathlib import Path

from localrag.core.models import Chunk, ChunkMetadata, FileMetadata, FileType
from localrag.providers import FastFeatureEmbeddingProvider, MockLLMProvider
from localrag.retrieval.orchestrator import RAGOrchestrator
from localrag.storage.sqlite_store import SQLiteStore

# (relative_path, chunks: [(chunk_id, section, text)])
CORPUS = [
    (
        "auth.py",
        [
            (
                "chk_jwt",
                "verify_jwt",
                "def verify_jwt(token):\n    '''Verify cryptographic JSON web tokens against the signing key.'''\n    return decode(token)",
            ),
            (
                "chk_session",
                "create_session",
                "def create_session(user):\n    '''Create a server side session after successful password authentication.'''\n    return store_session(user.id)",
            ),
        ],
    ),
    (
        "billing.py",
        [
            (
                "chk_invoice",
                "generate_invoice",
                "def generate_invoice(order):\n    '''Generate a PDF invoice listing line items, tax, and the total amount due.'''\n    return render_pdf(order)",
            ),
            (
                "chk_refund",
                "issue_refund",
                "def issue_refund(payment):\n    '''Refund a payment to the original card and record the transaction.'''\n    return gateway.refund(payment)",
            ),
        ],
    ),
    (
        "search.py",
        [
            (
                "chk_bm25",
                "bm25_rank",
                "def bm25_rank(query, index):\n    '''Rank documents with the Okapi BM25 lexical scoring function.'''\n    return index.lexical_search(query)",
            ),
            (
                "chk_vector",
                "vector_search",
                "def vector_search(query_vector, index):\n    '''Find semantically similar chunks by embedding vector cosine distance.'''\n    return index.vector_search(query_vector)",
            ),
        ],
    ),
]

# (question, expected gold relative_path)
QUESTIONS = [
    ("How does JWT verification work?", "auth.py"),
    ("How are user sessions created after login?", "auth.py"),
    ("How is a PDF invoice generated for an order?", "billing.py"),
    ("How do refunds to a credit card work?", "billing.py"),
    ("How does BM25 lexical ranking score documents?", "search.py"),
    ("How does semantic vector search find similar chunks?", "search.py"),
]

MIN_RECALL_AT_3 = 0.83  # at least 5/6 questions must cite the gold file in top-3


def _seed_store(store, embed_provider):
    for rel_path, chunks in CORPUS:
        store.upsert_file(
            FileMetadata(
                file_path=f"/dummy/{rel_path}",
                relative_path=rel_path,
                file_type=FileType.CODE,
                sha256=f"hash_{rel_path}",
            )
        )
        store.upsert_chunks(
            [
                Chunk(
                    text=text,
                    metadata=ChunkMetadata(
                        chunk_id=chunk_id,
                        file_path=f"/dummy/{rel_path}",
                        relative_path=rel_path,
                        file_type=FileType.CODE,
                        start_line=1,
                        end_line=5,
                        section_title=section,
                    ),
                    embedding=embed_provider.embed_text(text),
                )
                for chunk_id, section, text in chunks
            ]
        )


def test_retrieval_eval_recall_at_3():
    with tempfile.TemporaryDirectory() as tmpdir:
        embed_provider = FastFeatureEmbeddingProvider()
        with SQLiteStore(Path(tmpdir) / "index.db") as store:
            _seed_store(store, embed_provider)
            orchestrator = RAGOrchestrator(
                store=store,
                embedding_provider=embed_provider,
                llm_provider=MockLLMProvider(),
            )

            hits = 0
            for question, gold_path in QUESTIONS:
                response = orchestrator.ask(question, top_k=3, mode="hybrid")
                gold_files = {c.relative_path for c in response.citations}
                hit = gold_path in gold_files
                hits += hit
                assert response.retrieved_count >= 1, f"no retrieval for: {question}"

            recall = hits / len(QUESTIONS)
            assert recall >= MIN_RECALL_AT_3, (
                f"retrieval recall@3 regressed: {recall:.2f} "
                f"(need >= {MIN_RECALL_AT_3}, {hits}/{len(QUESTIONS)} gold files cited)"
            )


def test_retrieval_eval_is_deterministic():
    """Same corpus + questions → same citations across two fresh stores (no RNG drift)."""
    runs = []
    for _ in range(2):
        with tempfile.TemporaryDirectory() as tmpdir:
            embed_provider = FastFeatureEmbeddingProvider()
            with SQLiteStore(Path(tmpdir) / "index.db") as store:
                _seed_store(store, embed_provider)
                orchestrator = RAGOrchestrator(
                    store=store,
                    embedding_provider=embed_provider,
                    llm_provider=MockLLMProvider(),
                )
                run = []
                for question, _gold in QUESTIONS:
                    response = orchestrator.ask(question, top_k=3, mode="hybrid")
                    run.append(tuple(c.relative_path for c in response.citations))
                runs.append(run)
    assert runs[0] == runs[1]
