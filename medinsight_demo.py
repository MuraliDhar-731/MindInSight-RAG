"""Offline educational retrieval demo, separate from original MedInSight-RAG research."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
import re
from typing import Iterable

NOTICE = "Synthetic educational examples only; not clinical evidence or medical advice."
STOP = frozenset("a an the of on in for to and or does do is are what which how tell me about can it be with from".split())


@dataclass(frozen=True)
class Passage:
    id: str
    topic: str
    text: str


CORPUS = (
    Passage("S1", "DNA replication", "DNA replication uses an existing DNA strand as a template to synthesize a complementary strand."),
    Passage("S2", "RNA transcription", "During transcription, RNA polymerase synthesizes RNA from a DNA template."),
    Passage("S3", "Protein translation", "Ribosomes translate messenger RNA codons into an amino acid chain during protein synthesis."),
    Passage("S4", "Cellular respiration", "Mitochondria are associated with cellular respiration and ATP production in eukaryotic cells."),
    Passage("S5", "Diffusion", "Diffusion describes the net movement of particles from higher concentration toward lower concentration."),
    Passage("S6", "Enzyme catalysis", "Enzymes accelerate reactions by lowering activation energy without being consumed by the reaction."),
    Passage("S7", "Photosynthesis", "Photosynthesis converts light energy into chemical energy in photosynthetic organisms."),
)


def tokens(text: str) -> list[str]:
    return [word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in STOP]


class Retriever:
    """TF-IDF cosine similarity, trained only on this fixed in-memory corpus."""

    def __init__(self, corpus: Iterable[Passage] = CORPUS):
        self.corpus = tuple(corpus)
        if not self.corpus or len({p.id for p in self.corpus}) != len(self.corpus):
            raise ValueError("Corpus must have nonempty, unique passage identifiers.")
        docs = [tokens(f"{p.topic} {p.text}") for p in self.corpus]
        df = Counter(term for doc in docs for term in set(doc))
        self.idf = {term: math.log((1 + len(docs)) / (1 + freq)) + 1 for term, freq in df.items()}
        self.vectors = tuple(self.vector(doc) for doc in docs)

    def vector(self, words: Iterable[str]) -> dict[str, float]:
        count = Counter(word for word in words if word in self.idf)
        raw = {term: (1 + math.log(freq)) * self.idf[term] for term, freq in count.items()}
        norm = math.sqrt(sum(weight ** 2 for weight in raw.values()))
        return {term: weight / norm for term, weight in raw.items()} if norm else {}

    def retrieve(self, query: str, k: int = 3) -> list[tuple[Passage, float]]:
        if k < 1:
            raise ValueError("k must be positive")
        vector = self.vector(tokens(query))
        ranked = []
        for passage, doc in zip(self.corpus, self.vectors):
            score = sum(weight * doc.get(term, 0.0) for term, weight in vector.items())
            if score > 0:
                ranked.append((passage, min(score, 1.0)))
        return sorted(ranked, key=lambda item: (-item[1], item[0].id))[:k]

    def answer(self, query: str, k: int = 3) -> dict:
        hits = self.retrieve(query, k)
        result = {
            "notice": NOTICE,
            "query": query,
            "method": "TF-IDF cosine retrieval + extractive evidence quote",
            "retrieved": [{"id": p.id, "topic": p.topic, "evidence": p.text, "similarity": round(s, 6)} for p, s in hits],
            "answer": None,
            "citation": None,
        }
        if hits and hits[0][1] >= 0.30:
            passage, _ = hits[0]
            result["answer"] = passage.text
            result["citation"] = passage.id
            result["status"] = "quoted_evidence"
        else:
            result["status"] = "insufficient_fixture_overlap"
        return result


# Fixed fixture questions; these are not PubMedQA or a clinical benchmark.
QUESTIONS = (
    ("Which strand is a template in DNA replication?", "S1"),
    ("What does RNA polymerase synthesize during transcription?", "S2"),
    ("How do ribosomes translate RNA codons?", "S3"),
    ("What structures are associated with ATP production and cellular respiration?", "S4"),
    ("Which process describes particles moving between concentrations?", "S5"),
    ("How do enzymes lower activation energy?", "S6"),
    ("How do organisms convert light energy during photosynthesis?", "S7"),
    ("Who won the fictional intergalactic chess tournament?", None),
)


def evaluate(retriever: Retriever, k: int = 3) -> dict:
    rows = []
    for query, expected in QUESTIONS:
        result = retriever.answer(query, k)
        rank = next((i for i, source in enumerate(result["retrieved"], 1) if source["id"] == expected), None)
        grounded = any(source["id"] == result["citation"] and source["evidence"] == result["answer"] for source in result["retrieved"]) if result["answer"] is not None else result["citation"] is None
        rows.append({
            "query": query,
            "expected_source": expected,
            "retrieval_rank": rank,
            "citation": result["citation"],
            "citation_correct": result["citation"] == expected,
            "exact_evidence_match": grounded,
        })
    relevant = [r for r in rows if r["expected_source"] is not None]
    unknown = [r for r in rows if r["expected_source"] is None]
    return {
        "notice": NOTICE,
        "evaluation_scope": "Fixed toy fixture, not an estimate of generalization or medical accuracy",
        "k": k,
        "question_count": len(rows),
        "recall_at_k": sum(r["retrieval_rank"] is not None for r in relevant) / len(relevant),
        "mean_reciprocal_rank_at_k": sum(1 / r["retrieval_rank"] if r["retrieval_rank"] else 0 for r in relevant) / len(relevant),
        "citation_accuracy": sum(r["citation_correct"] for r in rows) / len(rows),
        "exact_evidence_consistency": sum(r["exact_evidence_match"] for r in rows) / len(rows),
        "unknown_query_abstention": sum(r["citation"] is None for r in unknown) / len(unknown),
        "cases": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask", help="Retrieve and quote a synthetic educational passage")
    ask.add_argument("question")
    ask.add_argument("--k", type=int, default=3)
    evaluation = sub.add_parser("evaluate", help="Run a deterministic toy-fixture evaluation")
    evaluation.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be positive")
    retriever = Retriever()
    output = retriever.answer(args.question, args.k) if args.command == "ask" else evaluate(retriever, args.k)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
