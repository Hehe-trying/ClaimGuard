import argparse
import functools
import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable
from typing import Any

from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from pypdf import PdfReader

from claimguard import config, embed
from claimguard.data import sha256_file
from claimguard.schemas import ClaimFacts, PolicyPassage, RedFlag

Embedder = Callable[[list[str]], list[list[float]]]

SOURCES_PATH = config.POLICIES_DIR / "sources.json"
ISO_DOC = "iso-pp0001-0918"
COLLECTION = "policy_passages"

CHUNKER_VERSION = "2"
MAX_CHARS = 1000
MIN_CHARS = 250
MIN_PAGE_CHARS = 200
WINDOW_CHARS = 800
WINDOW_OVERLAP = 100


def load_sources() -> list[dict[str, Any]]:
    return json.loads(SOURCES_PATH.read_text())


def state_documents() -> dict[str, str]:
    return {s["state"]: s["id"] for s in load_sources() if s["state"] != "ISO"}


def check_pdfs(sources: list[dict[str, Any]]) -> dict[str, str]:
    hashes, problems = {}, []
    for source in sources:
        path = config.POLICIES_DIR / f"{source['id']}.pdf"
        if not path.exists():
            problems.append(f"missing {path.name}: download it by hand from {source['url']}")
            continue
        hashes[source["id"]] = sha256_file(path)
        if hashes[source["id"]] != source["sha256"]:
            problems.append(f"{path.name} differs from the expected file at {source['url']}")
    if problems:
        raise SystemExit("\n".join(problems))
    return hashes


def extract_pages(path: Any) -> list[str]:
    return [page.extract_text() or "" for page in PdfReader(path).pages]


HYPHEN_BREAK = re.compile(r"([A-Za-z]+)-[ \t]*\n[ \t]*([A-Za-z]+)")


def _shape(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip())


def drop_repeated_lines(pages: list[str]) -> list[str]:
    counts: Counter[str] = Counter()
    for page in pages:
        counts.update({_shape(line) for line in page.splitlines() if line.strip()})
    repeated = {shape for shape, n in counts.items() if n >= max(2, len(pages) / 2)}
    return [
        "\n".join(
            line.rstrip()
            for line in page.splitlines()
            if line.strip() and _shape(line) not in repeated
        )
        for page in pages
    ]


def corpus_words(documents: Iterable[list[str]]) -> set[str]:
    words: set[str] = set()
    for pages in documents:
        for page in pages:
            words.update(re.findall(r"[a-z]+", HYPHEN_BREAK.sub(" ", page).lower()))
    return words


def rejoin_hyphens(text: str, words: set[str]) -> str:
    def join(match: re.Match[str]) -> str:
        first, second = match.group(1), match.group(2)
        joined = first + second
        return joined if joined.lower() in words else f"{first}-{second}"

    return HYPHEN_BREAK.sub(join, text)


def clean_documents(raw: dict[str, list[str]]) -> dict[str, list[tuple[int, str]]]:
    words = corpus_words(raw.values())
    cleaned = {}
    for doc, pages in raw.items():
        kept = []
        for number, text in enumerate(drop_repeated_lines(pages), start=1):
            text = rejoin_hyphens(text, words)
            if len(text) >= MIN_PAGE_CHARS:
                kept.append((number, text))
        cleaned[doc] = kept
    return cleaned


ENUMERATOR = re.compile(r"^\s*(\(?\d{1,2}[.)]|\(?[a-zA-Z][.)]|\([a-z]{1,4}\)|[A-Z]\s?[-–]\s)\s*\S")
SMALL_WORDS = {"and", "or", "of", "the", "to", "for", "a", "an", "in", "on", "by", "your", "with"}


def is_heading(line: str) -> bool:
    s = line.strip()
    if not 4 <= len(s) <= 70 or ENUMERATOR.match(s) or ";" in s:
        return False
    if s.endswith((".", ",", ":", "-")):
        return False
    words = re.findall(r"[A-Za-z’']+", s)
    if not 1 <= len(words) <= 9 or words[-1] in SMALL_WORDS:
        return False
    return s.isupper() or all(w[0].isupper() or w.lower() in SMALL_WORDS for w in words)


def split_clauses(text: str, heading: str) -> tuple[list[tuple[str, str]], str]:
    clauses: list[tuple[str, str]] = []
    current: list[str] = []
    for line in text.splitlines():
        starts_heading = is_heading(line)
        if (starts_heading or ENUMERATOR.match(line)) and current:
            clauses.append((heading, " ".join(current)))
            current = []
        if starts_heading:
            heading = line.strip()
        else:
            current.append(line.strip())
    if current:
        clauses.append((heading, " ".join(current)))
    return clauses, heading


def split_long(text: str) -> list[str]:
    words = text.split()
    if len(" ".join(words)) <= MAX_CHARS:
        return [" ".join(words)]
    pieces = []
    start = 0
    while True:
        end, length = start, 0
        while end < len(words) and (end == start or length + 1 + len(words[end]) <= WINDOW_CHARS):
            length += len(words[end]) + (1 if end > start else 0)
            end += 1
        pieces.append(" ".join(words[start:end]))
        if end == len(words):
            return pieces
        back, overlap = end, 0
        while back - 1 > start and overlap + len(words[back - 1]) + 1 <= WINDOW_OVERLAP:
            back -= 1
            overlap += len(words[back]) + 1
        start = back


def pack_clauses(clauses: list[tuple[str, str]]) -> list[tuple[str, str]]:
    passages: list[tuple[str, str]] = []
    first, section, text = "", "", ""
    for clause_heading, clause in clauses:
        for piece in split_long(clause):
            new_section = clause_heading != section
            addition = f"{clause_heading}. {piece}" if new_section and clause_heading else piece
            full = len(text) + 1 + len(addition) > MAX_CHARS
            if text and (full or (new_section and len(text) >= MIN_CHARS)):
                passages.append((first, text))
                text = ""
            if text:
                text = f"{text} {addition}"
            else:
                first, text = clause_heading, piece
            section = clause_heading
    if text:
        passages.append((first, text))
    return passages


def chunk_documents(
    cleaned: dict[str, list[tuple[int, str]]], states: dict[str, str]
) -> list[PolicyPassage]:
    passages = []
    for doc, pages in cleaned.items():
        heading = ""
        for page, text in pages:
            clauses, heading = split_clauses(text, heading)
            for n, (first, body) in enumerate(pack_clauses(clauses)):
                passages.append(
                    PolicyPassage(
                        id=f"{doc}:p{page:03d}:k{n:02d}",
                        doc=doc,
                        state=states[doc],
                        page=page,
                        heading=first,
                        text=f"[{first}] {body}" if first else body,
                    )
                )
    return passages


def index_key(pdf_hashes: dict[str, str]) -> str:
    settings = {
        "model": embed.MODEL_NAME,
        "chunker": CHUNKER_VERSION,
        "max_chars": MAX_CHARS,
        "min_chars": MIN_CHARS,
        "min_page_chars": MIN_PAGE_CHARS,
        "window_chars": WINDOW_CHARS,
        "window_overlap": WINDOW_OVERLAP,
        "pdfs": pdf_hashes,
    }
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def index_passages(
    passages: list[PolicyPassage], key: str, client: ClientAPI, embedder: Embedder
) -> Collection:
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    collection = client.create_collection(
        COLLECTION,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"index_key": key, "model": embed.MODEL_NAME},
        embedding_function=None,
    )
    collection.add(
        ids=[p.id for p in passages],
        embeddings=embedder([p.text for p in passages]),  # type: ignore[arg-type]
        documents=[p.text for p in passages],
        metadatas=[
            {"doc": p.doc, "state": p.state, "page": p.page, "heading": p.heading} for p in passages
        ],
    )
    return collection


def build_index(
    client: ClientAPI | None = None, embedder: Embedder = embed.embed, force: bool = False
) -> int:
    client = client or embed.chroma_client()
    sources = load_sources()
    key = index_key(check_pdfs(sources))
    if not force and COLLECTION in [c.name for c in client.list_collections()]:
        existing = client.get_collection(COLLECTION)
        if (existing.metadata or {}).get("index_key") == key:
            return existing.count()
    raw = {s["id"]: extract_pages(config.POLICIES_DIR / f"{s['id']}.pdf") for s in sources}
    passages = chunk_documents(clean_documents(raw), {s["id"]: s["state"] for s in sources})
    index_passages(passages, key, client, embedder)
    return len(passages)


@functools.cache
def open_index() -> Collection:
    collection = embed.chroma_client().get_collection(COLLECTION)
    if (collection.metadata or {}).get("index_key") != index_key(check_pdfs(load_sources())):
        raise RuntimeError("the policy index is stale: run `python -m claimguard.rag --build`")
    return collection


def search(
    query: str,
    documents: list[str] | None = None,
    k: int = 3,
    collection: Collection | None = None,
    embedder: Embedder = embed.embed,
) -> list[PolicyPassage]:
    collection = collection or open_index()
    where: Any = {"doc": {"$in": documents}} if documents else None
    result = collection.query(
        query_embeddings=embedder([query]),  # type: ignore[arg-type]
        n_results=k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    ids, texts = result["ids"][0], result["documents"][0]  # type: ignore[index]
    metas, distances = result["metadatas"][0], result["distances"][0]  # type: ignore[index]
    return [
        PolicyPassage(
            id=id_,
            doc=str(meta["doc"]),
            state=str(meta["state"]),
            page=int(meta["page"]),  # type: ignore[arg-type]
            heading=str(meta["heading"]),
            text=text,
            score=round(1 - distance, 4),
        )
        for id_, text, meta, distance in zip(ids, texts, metas, distances, strict=True)
    ]


def retrieve(
    query: str, policy_state: str | None = None, k: int = 3, **kwargs: Any
) -> list[PolicyPassage]:
    documents = [state_documents()[policy_state], ISO_DOC] if policy_state else None
    return search(query, documents, k, **kwargs)


INCIDENT_TOPICS = {
    "Vehicle Theft": "theft of the car: other than collision (comprehensive) coverage, "
    "transportation expenses, and the duty to report a theft to the police",
    "Parked Car": "damage to a parked car: other than collision coverage, hit-and-run",
    "Single Vehicle Collision": "collision coverage for a single-vehicle accident",
    "Multi-vehicle Collision": "collision coverage and liability for an accident with "
    "another vehicle",
}
RED_FLAG_TOPICS = {
    "major_damage": "limit of liability and payment of loss for major damage",
    "high_claim_to_premium": "limit of liability and loss settlement",
    "early_claim": "fraud, misrepresentation and concealment",
}


def policy_query(facts: ClaimFacts, red_flags: list[RedFlag]) -> str:
    parts = [INCIDENT_TOPICS[facts.incident_type]]
    if facts.police_report_available is False:
        parts.append("a loss with no police report")
    parts += [RED_FLAG_TOPICS[flag.name] for flag in red_flags if flag.name in RED_FLAG_TOPICS]
    parts.append("duties after an accident or loss")
    return "; ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or query the policy index.")
    parser.add_argument("--build", action="store_true", help="build the index if it is stale")
    parser.add_argument("--force", action="store_true", help="rebuild even if up to date")
    parser.add_argument("--query", help="print the top 3 passages for a question")
    parser.add_argument("--state", help="the policy state to filter by, e.g. OH")
    args = parser.parse_args()
    if args.build or args.force:
        count = build_index(force=args.force)
        print(f"policy index: {count} passages in {config.CHROMA_DIR.relative_to(config.ROOT)}")
    if args.query:
        for p in retrieve(args.query, args.state):
            print(f"{p.score:.3f}  {p.id}  {p.text[:110]}")


if __name__ == "__main__":
    main()
