"""Phase 2 — interpretable feature extraction.

    from features.extract import FeatureExtractor
    fx = FeatureExtractor()
    vec = fx.extract("Write a Python function that ...")   # dict[str, float]

The thesis of this project is that a substantial part of the routing decision is
explainable by measurable, human-legible properties of a query. This file is
where that claim is made concrete enough to be falsified. Every prior published
router (see research/prior_art.md) routes on an opaque embedding; here the
embedding is the *control condition* (features/embed.py) and these features are
the treatment.

Four groups, each mapping to a hypothesis about *why* a 7-8B model fails:

  complexity  -- it loses the thread over multi-step, branching instructions
  knowledge   -- it does not know the fact (rare entities, niche domains, recency)
  format      -- it violates explicit structural or length constraints
  linguistic  -- the phrasing is unusual or vague and it misreads the intent

`FEATURE_GROUPS` exists so Phase 4's ablation can remove a whole hypothesis and
measure what it was worth. That ablation is the actual test of the thesis: a
group that can be deleted for free was never explaining anything.

Design constraints
------------------
* **Deterministic and query-only.** No API calls, no model responses. A feature
  the router could not compute before calling anything is not a feature, it is
  leakage.
* **Cheap.** The whole point of predict-then-route is that the router costs
  microseconds against a model call's hundreds of milliseconds. Router overhead
  is a reported metric (spec 5.1 item 7) with a stated 100ms budget.
* **Signed, not absolute.** Features are recorded raw; scaling belongs in the
  model pipeline, so a coefficient stays interpretable in the feature's own
  units.

Word rarity without a frequency corpus
--------------------------------------
"Entity rarity" and "vocabulary sophistication" need a notion of how common a
word is. Rather than ship a frequency list, this uses **GPT-2 subword
fertility**: how many BPE pieces a word splits into. BPE merges are learned in
frequency order, so common words are one token ("cat" -> 1) and rare ones
fragment ("heteroskedasticity" -> 5). It is a proxy, and its limitation is
stated in results/summary.md: fertility measures *training-corpus* frequency,
which correlates with but is not identical to the knowledge a model holds. It is
also arguably the *better* proxy for this task, since it is measured on text of
the kind these models were trained on.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from typing import Iterable

# ---------------------------------------------------------------------- #
# lexicons
# ---------------------------------------------------------------------- #
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])|\n{2,}")
_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*")
_NUMBER = re.compile(r"\b\d+(?:[.,]\d+)*\b")
_YEAR = re.compile(r"\b(?:1[89]\d{2}|20\d{2})\b")
_ACRONYM = re.compile(r"\b[A-Z]{2,6}\b")
_CODE_FENCE = re.compile(r"```|\bdef \w+\(|\bclass \w+|;\s*$", re.M)
_BULLET = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+", re.M)
_UNIT = re.compile(r"\b\d+\s*(?:kg|km|cm|mm|mg|ml|lb|oz|ft|in|hz|ghz|mhz|gb|mb|kb|%)\b|[$€£¥]\d|\d\s*°", re.I)

_CONJUNCTIONS = ("and then", " also ", "additionally", "furthermore", "moreover",
                 "as well as", "in addition", "besides that", "along with")
_REASONING = ("if ", "then ", "given that", "assuming", "suppose", "therefore",
              "hence", "thus ", "because", "since ", "implies", "follows that",
              "in order to", "so that", "consequently", "as a result",
              "provided that", "unless")
_BRANCHING = ("if ", "when ", "unless", "otherwise", "either", " or ", "depending",
              "in case", "whenever", "should the")
_LOOPING = ("each ", "every ", "all of", "for all", "iterate", "repeat", "per ")
_MATH_WORDS = ("calculate", "compute", "solve", "derive", "probability", "integral",
               "derivative", "equation", "sum of", "product of", "percentage",
               "average", "mean of", "median", "variance", "factorial", "modulo",
               "prove", "theorem", "matrix", "vector", "logarithm")
_TEMPORAL = ("recent", "recently", "current", "currently", "latest", "today",
             "this year", "last year", "nowadays", "as of", "up to date",
             "up-to-date", "modern", "now ", "these days", "at present")
_CITATION = ("cite", "citation", "source", "sources", "reference", "references",
             "according to", "evidence", "study shows", "research shows",
             "statistics", "data shows")

_DOMAIN_LEXICON: dict[str, tuple[str, ...]] = {
    "legal": ("law", "legal", "contract", "clause", "liability", "statute",
              "plaintiff", "defendant", "jurisdiction", "court", "tort",
              "compliance", "regulation", "gdpr", "patent", "litigation"),
    # "treatment" is deliberately absent: it fires on "tax treatment",
    # "treatment of the data", etc. Keyword domain detection is a cheap proxy
    # and its false-positive rate is a stated limitation, but the obvious
    # cross-domain homonyms are worth removing rather than tolerating.
    "medical": ("patient", "diagnosis", "diagnos", "symptom", "clinical",
                "dosage", "therapy", "disease", "medication", "surgical",
                "prognosis", "mg/kg", "pathology", "syndrome"),
    "technical": ("function", "code", "api", "algorithm", "database", "server",
                  "python", "javascript", "compile", "debug", "kubernetes",
                  "docker", "sql", "latency", "throughput", "repository",
                  "framework", "endpoint", "runtime", "typescript", "regex"),
    "math": ("theorem", "proof", "equation", "integral", "derivative", "matrix",
             "polynomial", "probability", "algebra", "geometry", "calculus",
             "logarithm", "eigenvalue", "modulo"),
    "creative": ("story", "poem", "write a", "narrative", "character", "novel",
                 "screenplay", "lyrics", "blog post", "compose", "fiction",
                 "dialogue", "essay", "haiku"),
    "business": ("revenue", "market", "customer", "strategy", "roi", "kpi",
                 "stakeholder", "profit", "pricing", "b2b", "saas", "churn",
                 "forecast", "investor", "margin"),
}

_FORMAT_JSON = ("json", "as json", "json format", "{\"", "key-value", "schema")
_FORMAT_TABLE = ("table", "tabular", "| ---", "columns", "rows", "spreadsheet", "csv")
_FORMAT_LIST = ("bullet", "list of", "numbered list", "enumerate", "itemize", "steps:")
_FORMAT_CODE = ("code", "function", "script", "implement", "program", "snippet",
                "class ", "method", "```")
_FORMAT_MD = ("markdown", "headings", "heading", "bold", "italic", "## ")

_LENGTH_CONSTRAINT = re.compile(
    r"\b(?:at (?:most|least)|no more than|no less than|under|over|within|exactly|"
    r"maximum|minimum|max|min|up to)\s+\d+\s*(?:words?|sentences?|paragraphs?|"
    r"characters?|chars?|lines?|bullet|items?|pages?)\b"
    r"|\b\d+\s*(?:words?|sentences?|paragraphs?|characters?|lines?)\s*(?:or (?:less|fewer|more))?\b"
    r"|\b(?:one|two|three|four|five)[- ](?:sentence|paragraph|word|line)\b",
    re.I,
)
_PERSONA = ("act as", "you are a", "you're a", "pretend", "roleplay", "role-play",
            "in the style of", "as if you were", "assume the role", "imagine you are",
            "tone", "voice of", "persona", "speak like", "write like")
_LANGUAGE = re.compile(
    r"\b(?:in|into|to)\s+(?:spanish|french|german|chinese|japanese|korean|italian|"
    r"portuguese|russian|arabic|hindi|dutch|polish|turkish|swedish)\b", re.I
)

_CONSTRAINT_MARKERS = ("must", "should", "need to", "required", "ensure", "make sure",
                       "only", "exactly", "at least", "at most", "no more than",
                       "be sure to", "important:", "note:", "remember to")
_NEGATIVE_MARKERS = ("do not", "don't", "never", "avoid", "without", "no ",
                     "exclude", "omit", "refrain", "must not", "shouldn't")
_STEPWISE = ("step by step", "step-by-step", "explain your reasoning",
             "show your work", "walk me through", "reason through", "think through")

_VAGUE = ("make it better", "improve it", "fix it", "something like", "etc",
          "and so on", "as needed", "as appropriate", "somehow", "or whatever",
          "you know", "stuff", "things", "nice", "good", "better")
_LEADING_PRONOUN = re.compile(r"^\s*(?:it|this|that|they|these|those|he|she)\b", re.I)


# ---------------------------------------------------------------------- #
@functools.lru_cache(maxsize=1)
def _tokenizer(revision: str | None = None):
    """GPT-2 BPE tokenizer, used for token counts and the rarity proxy.

    Cached at module level: constructing it costs ~200ms and doing that per
    query would dominate the router-overhead measurement.
    """
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2", **({"revision": revision} if revision else {}))
    # We only ever count tokens -- never feed them to the model -- so the 1024
    # position limit is irrelevant. Raising it suppresses a per-call warning
    # that would otherwise fire on every long Arena-Hard prompt.
    tok.model_max_length = int(1e9)
    return tok


def _count(text: str, needles: Iterable[str]) -> int:
    return sum(text.count(n) for n in needles)


# ---------------------------------------------------------------------- #
@dataclass
class FeatureExtractor:
    """Query -> interpretable feature vector.

    Construct once and reuse; the tokenizer is cached but the object is cheap.
    """

    use_tokenizer: bool = True
    tokenizer_revision: str | None = None

    # ------------------------------------------------------------------ #
    def extract(self, query: str) -> dict[str, float]:
        q = query or ""
        lower = q.lower()
        words = _WORD.findall(q)
        lower_words = [w.lower() for w in words]
        sentences = [s for s in _SENT_SPLIT.split(q.strip()) if s.strip()]
        n_words = max(len(words), 1)
        n_sent = max(len(sentences), 1)

        # Tokenize once per query, not once per feature group. Both the
        # knowledge and linguistic groups need per-word BPE fertilities, and
        # computing them twice put extraction over the 100ms router budget.
        fert = self._fertilities(words)

        feats: dict[str, float] = {}
        feats.update(self._complexity(q, lower, words, sentences, n_words, n_sent))
        feats.update(self._knowledge(q, lower, words, n_words, fert))
        feats.update(self._format(q, lower, n_words))
        feats.update(self._linguistic(q, lower, words, lower_words, n_words, fert))
        return feats

    # -- group: complexity --------------------------------------------- #
    def _complexity(self, q, lower, words, sentences, n_words, n_sent) -> dict[str, float]:
        n_tok = float(len(_tokenizer(self.tokenizer_revision).encode(q))) if self.use_tokenizer and q else float(n_words)
        branching = _count(lower, _BRANCHING)
        looping = _count(lower, _LOOPING)
        return {
            "c_token_count": n_tok,
            "c_word_count": float(len(words)),
            "c_char_count": float(len(q)),
            "c_sentence_count": float(len(sentences)),
            "c_mean_sentence_words": float(n_words / n_sent),
            "c_question_marks": float(q.count("?")),
            # Distinct instructions: bullets/numbering plus additive conjunctions.
            # A 7B model's failures cluster where several asks must all be held
            # in mind at once, which is not the same as the query being long.
            "c_bullet_items": float(len(_BULLET.findall(q))),
            "c_additive_conjunctions": float(_count(lower, _CONJUNCTIONS)),
            "c_subtask_count": float(len(_BULLET.findall(q)) + _count(lower, _CONJUNCTIONS) + q.count("?")),
            "c_reasoning_markers": float(_count(lower, _REASONING)),
            "c_branching_markers": float(branching),
            # Cyclomatic complexity of the *instruction*, by analogy with code:
            # one path, plus one per branch, plus one per iteration.
            "c_cyclomatic": float(1 + branching + looping),
            "c_math_markers": float(_count(lower, _MATH_WORDS)),
            "c_digit_count": float(sum(ch.isdigit() for ch in q)),
            "c_arithmetic_symbols": float(sum(q.count(s) for s in "+-*/=^%")),
            "c_multistep_math": float(
                _count(lower, _MATH_WORDS) >= 1 and len(_NUMBER.findall(q)) >= 2
            ),
            "c_max_bracket_depth": float(self._max_depth(q)),
            "c_has_code": float(bool(_CODE_FENCE.search(q))),
        }

    @staticmethod
    def _max_depth(q: str) -> int:
        pairs = {"(": ")", "[": "]", "{": "}"}
        closing = {v: k for k, v in pairs.items()}
        depth = best = 0
        for ch in q:
            if ch in pairs:
                depth += 1
                best = max(best, depth)
            elif ch in closing:
                depth = max(0, depth - 1)
        return best

    # -- group: knowledge demand --------------------------------------- #
    def _knowledge(self, q, lower, words, n_words, fert) -> dict[str, float]:
        # Proper-noun proxy: capitalized words that are not sentence-initial.
        # Deliberately not a real NER model -- an NER dependency would add
        # ~100ms to router overhead and is not obviously more accurate on the
        # short, oddly-punctuated text that benchmark prompts consist of.
        proper_idx = [
            i for i, w in enumerate(words)
            if w[0].isupper() and i > 0 and not words[i - 1].endswith((".", "!", "?"))
        ]
        proper = [words[i] for i in proper_idx]
        proper_fert = [fert[i] for i in proper_idx] if fert else []

        domain_scores = {
            f"k_domain_{name}": float(sum(1 for kw in kws if kw in lower))
            for name, kws in _DOMAIN_LEXICON.items()
        }
        top = max(_DOMAIN_LEXICON, key=lambda d: domain_scores[f"k_domain_{d}"])
        specialised = sum(domain_scores.values())

        return {
            "k_proper_noun_count": float(len(proper)),
            "k_proper_noun_ratio": float(len(proper) / n_words),
            # Entity rarity: how badly BPE fragments the proper nouns. High
            # values mean names the tokenizer -- and, by proxy, the pretraining
            # corpus -- rarely saw.
            "k_entity_rarity_mean": float(sum(proper_fert) / len(proper_fert)) if proper_fert else 1.0,
            "k_entity_rarity_max": float(max(proper_fert)) if proper_fert else 1.0,
            "k_rare_word_ratio": float(sum(1 for f in fert if f >= 2) / max(len(fert), 1)),
            "k_max_word_fertility": float(max(fert)) if fert else 1.0,
            "k_acronym_count": float(len(_ACRONYM.findall(q))),
            "k_number_count": float(len(_NUMBER.findall(q))),
            "k_year_count": float(len(_YEAR.findall(q))),
            "k_unit_count": float(len(_UNIT.findall(q))),
            "k_temporal_markers": float(_count(lower, _TEMPORAL)),
            "k_asks_for_citation": float(any(c in lower for c in _CITATION)),
            "k_specialised_term_count": float(specialised),
            "k_is_specialised": float(specialised >= 2),
            "k_top_domain_score": float(domain_scores[f"k_domain_{top}"]),
            **domain_scores,
        }

    def _fertilities(self, words: list[str]) -> list[int]:
        """BPE pieces per word, aligned with `words`. The rarity proxy.

        One batched tokenizer call, not one per word: the per-word loop was
        ~150ms on a 40-word query and blew the router-overhead budget on its
        own. Leading space matters -- GPT-2 encodes " cat" as one token and
        "cat" as another -- so each word is prefixed to reflect mid-sentence
        usage.
        """
        if not self.use_tokenizer or not words:
            return []
        encoded = _tokenizer(self.tokenizer_revision)([" " + w for w in words], add_special_tokens=False)
        return [len(ids) for ids in encoded["input_ids"]]

    # -- group: format / constraint ------------------------------------ #
    def _format(self, q, lower, n_words) -> dict[str, float]:
        n_constraints = _count(lower, _CONSTRAINT_MARKERS)
        n_negative = _count(lower, _NEGATIVE_MARKERS)
        structured = [
            float(any(t in lower for t in _FORMAT_JSON)),
            float(any(t in lower for t in _FORMAT_TABLE)),
            float(any(t in lower for t in _FORMAT_LIST)),
            float(any(t in lower for t in _FORMAT_CODE)),
            float(any(t in lower for t in _FORMAT_MD)),
        ]
        return {
            "f_wants_json": structured[0],
            "f_wants_table": structured[1],
            "f_wants_list": structured[2],
            "f_wants_code": structured[3],
            "f_wants_markdown": structured[4],
            "f_structured_output": float(any(structured)),
            "f_structured_kinds": float(sum(structured)),
            "f_length_constraint": float(bool(_LENGTH_CONSTRAINT.search(q))),
            "f_persona_request": float(any(p in lower for p in _PERSONA)),
            "f_language_constraint": float(bool(_LANGUAGE.search(q))),
            "f_stepwise_request": float(any(s in lower for s in _STEPWISE)),
            "f_constraint_count": float(n_constraints),
            "f_negative_constraint_count": float(n_negative),
            # Negative constraints ("do not include X") are the classic small-model
            # failure: the instruction is understood and then violated. Tracked
            # separately from positive constraints for exactly that reason.
            "f_negative_constraint_ratio": float(n_negative / max(n_constraints + n_negative, 1)),
            "f_total_constraints": float(
                n_constraints + n_negative + sum(structured)
                + bool(_LENGTH_CONSTRAINT.search(q))
                + any(p in lower for p in _PERSONA)
            ),
            "f_constraint_density": float(
                (n_constraints + n_negative) / max(n_words / 100, 1e-6)
            ),
        }

    # -- group: linguistic --------------------------------------------- #
    def _linguistic(self, q, lower, words, lower_words, n_words, fert) -> dict[str, float]:
        content = [w for w in lower_words if len(w) > 3]
        uniq = len(set(lower_words))
        vague_hits = _count(lower, _VAGUE)
        leading_pronoun = float(bool(_LEADING_PRONOUN.match(q.strip())))
        pronouns = sum(1 for w in lower_words if w in {"it", "this", "that", "they", "them", "these", "those"})

        return {
            "l_type_token_ratio": float(uniq / n_words),
            "l_mean_word_len": float(sum(len(w) for w in words) / n_words) if words else 0.0,
            "l_long_word_ratio": float(sum(1 for w in words if len(w) >= 10) / n_words),
            # Vocabulary sophistication: mean BPE fertility over content words.
            "l_vocab_sophistication": float(sum(fert) / len(fert)) if fert else 1.0,
            "l_content_word_ratio": float(len(content) / n_words),
            "l_uppercase_ratio": float(sum(ch.isupper() for ch in q) / max(len(q), 1)),
            "l_punct_density": float(sum(not ch.isalnum() and not ch.isspace() for ch in q) / max(len(q), 1)),
            "l_leading_pronoun": leading_pronoun,
            "l_pronoun_density": float(pronouns / n_words),
            "l_vague_markers": float(vague_hits),
            # Composite: the three independent ways a query can be underspecified.
            # Kept alongside its parts so a model can use either, and the
            # correlation check in analysis/feature_exploration.ipynb can say
            # whether the composite earned its place.
            "l_ambiguity_score": float(vague_hits + leading_pronoun + (pronouns / n_words) * 5),
            "l_imperative_start": float(
                bool(words) and words[0].lower() in {
                    "write", "create", "explain", "describe", "list", "give",
                    "make", "generate", "find", "compute", "calculate", "tell",
                    "show", "summarize", "translate", "convert", "implement",
                    "analyze", "compare", "design", "build", "solve",
                }
            ),
        }


# ---------------------------------------------------------------------- #
# group registry — consumed by the Phase 4 ablation study
# ---------------------------------------------------------------------- #
FEATURE_GROUPS: dict[str, str] = {
    "complexity": "c_",
    "knowledge": "k_",
    "format": "f_",
    "linguistic": "l_",
}


def group_of(name: str) -> str:
    for group, prefix in FEATURE_GROUPS.items():
        if name.startswith(prefix):
            return group
    return "other"


@functools.lru_cache(maxsize=1)
def feature_names() -> tuple[str, ...]:
    """Stable, sorted feature order. Cached so train and inference cannot drift."""
    probe = FeatureExtractor(use_tokenizer=False).extract("Probe query: if x > 1, list 3 items in JSON.")
    return tuple(sorted(probe))


def extract_many(queries: list[str], extractor: FeatureExtractor | None = None):
    """Feature matrix for a list of queries. Returns (X, names)."""
    import numpy as np

    fx = extractor or FeatureExtractor()
    names = feature_names()
    rows = [[float(row.get(n, 0.0)) for n in names] for row in map(fx.extract, queries)]
    return np.asarray(rows, dtype=float), list(names)
