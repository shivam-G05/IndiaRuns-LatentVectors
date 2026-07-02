"""Structured understanding of the released Redrob JD.

This is a hand-curated extraction, not a keyword bag. It exists because the
compute constraints (no network, no GPU, 5 minutes) rule out re-deriving this
understanding with an LLM call at ranking time — so a human (with an LLM as a
drafting aid, per the AI-tools declaration) reads the JD once, and the
ranking engine treats this file as ground truth about what the role needs.

If a different JD is supplied at runtime (e.g. via the demo dashboard),
`build_dynamic_jd_profile` derives a best-effort profile from local, offline
NLP heuristics instead of this curated one.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class JDProfile:
    title_keywords: tuple[str, ...]
    query_text: str

    required_skill_groups: tuple[tuple[str, ...], ...]
    nice_to_have_skill_groups: tuple[tuple[str, ...], ...]

    experience_min: float
    experience_ideal_low: float
    experience_ideal_high: float
    experience_max: float

    preferred_locations: tuple[str, ...]
    acceptable_locations: tuple[str, ...]

    disqualifier_terms_research_only: tuple[str, ...] = field(default_factory=tuple)
    disqualifier_terms_production: tuple[str, ...] = field(default_factory=tuple)
    disqualifier_terms_management: tuple[str, ...] = field(default_factory=tuple)
    services_company_terms: tuple[str, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Required skill *groups*. Each group is a set of interchangeable terms — the
# JD is explicit that "the specific tech doesn't matter; the operational
# experience does", so a candidate only needs one hit per group, not all of
# them literally.
# ---------------------------------------------------------------------------
_EMBEDDINGS_GROUP = (
    "embedding", "embeddings", "sentence-transformers", "sentence transformers",
    "openai embeddings", "bge", "e5", "text embedding", "dense retrieval",
)
_VECTOR_DB_GROUP = (
    "pinecone", "weaviate", "qdrant", "milvus", "opensearch", "elasticsearch",
    "faiss", "vector database", "vector db", "hybrid search",
)
_PYTHON_GROUP = ("python",)
_EVAL_GROUP = (
    "ndcg", "mrr", "map", "mean average precision", "a/b test", "ab testing",
    "offline evaluation", "online evaluation", "evaluation framework",
    "ranking evaluation", "learning to rank", "learning-to-rank",
)
_RETRIEVAL_RANKING_GROUP = (
    "retrieval", "ranking", "search", "recommendation", "recommender",
    "information retrieval", "bm25", "reranking", "re-ranking",
)
_LLM_GROUP = (
    "llm", "large language model", "rag", "retrieval augmented generation",
    "fine-tuning", "finetuning", "lora", "qlora", "peft", "prompt engineering",
)

REQUIRED_SKILL_GROUPS: tuple[tuple[str, ...], ...] = (
    _EMBEDDINGS_GROUP,
    _VECTOR_DB_GROUP,
    _PYTHON_GROUP,
    _EVAL_GROUP,
)

NICE_TO_HAVE_SKILL_GROUPS: tuple[tuple[str, ...], ...] = (
    _LLM_GROUP,
    ("xgboost", "gradient boosting", "learning to rank", "neural ranking"),
    ("recruiting", "hr tech", "hr-tech", "marketplace", "job matching"),
    ("distributed systems", "large-scale inference", "scalability", "kubernetes", "spark"),
    ("open source", "open-source", "github", "oss"),
    _RETRIEVAL_RANKING_GROUP,
)

SERVICES_COMPANY_TERMS = (
    "tcs", "infosys", "wipro", "accenture", "capgemini", "cognizant",
    "hcl", "tech mahindra", "mphasis", "it services",
)

RESEARCH_ONLY_TERMS = (
    "research scientist", "research fellow", "postdoc", "post-doc",
    "academic", "phd researcher", "research lab", "research-only",
)

PRODUCTION_TERMS = (
    "shipped", "deployed", "production", "scaled", "users", "launched",
    "rolled out", "live traffic", "real users",
)

MANAGEMENT_ONLY_TERMS = (
    "engineering manager", "director", "vp of engineering", "head of engineering",
    "chief technology officer", "cto", "tech lead", "architect",
)

QUERY_TEXT = (
    "Senior AI Engineer, founding engineering team at an early-stage AI-native "
    "talent-intelligence startup. Owns the intelligence layer: ranking, retrieval, "
    "and matching systems deciding what recruiters and candidates see. "
    "Ideal candidate: 6-8 years total experience, 4-5 years in applied ML/AI roles "
    "at product companies (not pure services). Has shipped at least one end-to-end "
    "ranking, search, or recommendation system to real users at meaningful scale. "
    "Production experience with embeddings-based retrieval (sentence-transformers, "
    "OpenAI embeddings, BGE, E5) deployed to real users, handling embedding drift, "
    "index refresh, and retrieval-quality regression. Production experience with "
    "vector databases or hybrid search infrastructure such as Pinecone, Weaviate, "
    "Qdrant, Milvus, OpenSearch, Elasticsearch, or FAISS. Strong Python and code "
    "quality. Hands-on experience designing evaluation frameworks for ranking "
    "systems: NDCG, MRR, MAP, offline-to-online correlation, A/B test "
    "interpretation. Comfortable with both deep ML systems work and scrappy "
    "product-engineering delivery. Not a fit: pure research background with no "
    "production deployment; AI experience limited to recent (<12 months) "
    "LangChain-plus-OpenAI-API projects with no earlier production ML experience; "
    "senior engineers who have not written production code in the last 18 months "
    "because they moved into pure architecture or tech-lead roles."
)

DEFAULT_JD_PROFILE = JDProfile(
    title_keywords=(
        "ai engineer", "ml engineer", "machine learning engineer", "applied scientist",
        "search engineer", "ranking engineer", "recommender", "data scientist",
        "nlp engineer", "research engineer",
    ),
    query_text=QUERY_TEXT,
    required_skill_groups=REQUIRED_SKILL_GROUPS,
    nice_to_have_skill_groups=NICE_TO_HAVE_SKILL_GROUPS,
    experience_min=2.0,
    experience_ideal_low=5.0,
    experience_ideal_high=9.0,
    experience_max=15.0,
    preferred_locations=("pune", "noida"),
    acceptable_locations=(
        "hyderabad", "mumbai", "delhi", "delhi ncr", "gurgaon", "gurugram",
        "bangalore", "bengaluru", "india",
    ),
    disqualifier_terms_research_only=RESEARCH_ONLY_TERMS,
    disqualifier_terms_production=PRODUCTION_TERMS,
    disqualifier_terms_management=MANAGEMENT_ONLY_TERMS,
    services_company_terms=SERVICES_COMPANY_TERMS,
)


def build_dynamic_jd_profile(jd_text: str) -> JDProfile:
    """Best-effort JD profile for arbitrary text pasted into the demo dashboard.

    Reuses the default skill taxonomy (still no keyword-only matching) but
    swaps in the pasted text as the semantic query and takes the experience
    band from the default profile as a neutral prior. This path is only used
    by the interactive dashboard, never by the scored `rank.py`.
    """
    return JDProfile(
        title_keywords=DEFAULT_JD_PROFILE.title_keywords,
        query_text=jd_text.strip() or DEFAULT_JD_PROFILE.query_text,
        required_skill_groups=DEFAULT_JD_PROFILE.required_skill_groups,
        nice_to_have_skill_groups=DEFAULT_JD_PROFILE.nice_to_have_skill_groups,
        experience_min=DEFAULT_JD_PROFILE.experience_min,
        experience_ideal_low=DEFAULT_JD_PROFILE.experience_ideal_low,
        experience_ideal_high=DEFAULT_JD_PROFILE.experience_ideal_high,
        experience_max=DEFAULT_JD_PROFILE.experience_max,
        preferred_locations=DEFAULT_JD_PROFILE.preferred_locations,
        acceptable_locations=DEFAULT_JD_PROFILE.acceptable_locations,
        disqualifier_terms_research_only=DEFAULT_JD_PROFILE.disqualifier_terms_research_only,
        disqualifier_terms_production=DEFAULT_JD_PROFILE.disqualifier_terms_production,
        disqualifier_terms_management=DEFAULT_JD_PROFILE.disqualifier_terms_management,
        services_company_terms=DEFAULT_JD_PROFILE.services_company_terms,
    )
