"""Rule-based Indonesian aspect sentiment extraction and database synchronization."""
import json
import logging
import re
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
logger = logging.getLogger('cafind.absa')
with Path(__file__).with_name('absa_lexicon.json').open(encoding='utf-8') as lexicon_file:
    LEXICON = json.load(lexicon_file)

ASPECT_LEXICONS: Dict[str, List[str]] = LEXICON['aspects']
POSITIVE_TERMS = set(LEXICON['positive'])
NEGATIVE_TERMS = set(LEXICON['negative'])
NEGATION_TERMS = set(LEXICON['negation'])
MODIFIER_WEIGHTS = LEXICON['modifiers']
ALIASES = LEXICON['slang']
NOMINALS = set(LEXICON['nominals_with_nya'])
PRICE_BONUS_TERMS = set(LEXICON['price_bonus'])
PRICE_VALUE_TERMS = set(LEXICON['price_value'])
FACILITY_SPEED_TERMS = set(LEXICON['facility_speed'])
FACILITY_QUANTITY_TERMS = set(LEXICON['facility_quantity'])
FACILITY_AVAILABILITY_TERMS = set(LEXICON['facility_availability'])
FACILITY_SHORTAGE_TERMS = set(LEXICON['facility_shortage'])
LEXICON_WORDS = set().union(POSITIVE_TERMS, NEGATIVE_TERMS, NOMINALS, ALIASES)
MODIFIER_SCOPE = MODIFIER_WEIGHTS.keys() | set(LEXICON['negation_connectors'])
SENTIMENT_TERMS = POSITIVE_TERMS | NEGATIVE_TERMS
PHRASE_PATTERNS = [re.escape(term).replace(r'\ ', r'\s+') for term in sorted(SENTIMENT_TERMS) if ' ' in term]
PHRASE_TOKENS = re.compile(r'\b(?:' + '|'.join([*PHRASE_PATTERNS, r'\w+']) + r')\b')


def normalize_clause(clause: str) -> str:
    def normalize_word(match: re.Match) -> str:
        word = match.group()
        if word not in LEXICON_WORDS:
            collapsed = re.sub(r'(.)\1+$', r'\1', word)
            if collapsed in LEXICON_WORDS or (collapsed.endswith('nya') and collapsed[:-3] in NOMINALS):
                word = collapsed
        if word.endswith('nya') and word[:-3] in NOMINALS:
            word = word[:-3]
        return ALIASES.get(word, word)

    return re.sub(r'\b\w+\b', normalize_word, clause.lower())


def tokenize_clause(normalized: str) -> list[str]:
    tokens = PHRASE_TOKENS.findall(normalized)
    return [' '.join(token.split()) for token in tokens]


@dataclass
class AspectResult:
    aspect: str
    sentiment: str
    confidence: float
    evidence: str

class ABSAPipeline:

    def __init__(self):
        self.compiled_aspects = self._compile_aspects()

    def _compile_aspects(self) -> Dict[str, List[re.Pattern]]:
        compiled = {}
        for aspect, terms in ASPECT_LEXICONS.items():
            compiled[aspect] = [re.compile('\\b' + re.escape(kw) + '\\b', re.IGNORECASE) for kw in terms]
        return compiled

    def _split_into_clauses(self, text: str) -> List[str]:
        """Splits full review text into semantic clauses using punctuation and conjunctions."""
        delims = '[.,;!?\\n\\r]+|\\b(?:tetapi|tapi|namun|sedangkan|padahal|walaupun|meskipun)\\b'
        raw_clauses = re.split(delims, text, flags=re.IGNORECASE)
        cleaned = [c.strip() for c in raw_clauses if len(c.strip()) > 2]
        return cleaned if cleaned else [text.strip()]

    def analyze_clause_sentiment(self, clause: str, target_aspect: str, *, trace=None) -> Tuple[str, float]:
        """
        Calculates sentiment polarity and confidence for a single clause
        targeting a specific aspect.
        """
        normalized = normalize_clause(clause)
        tokens = tokenize_clause(normalized)
        if trace is not None:
            trace.update(normalized=normalized, tokens=tokens, adjustments=[],
                         positive=0.0, negative=0.0, difference=0.0, total=0.0)
        if not tokens:
            return ('neutral', 0.6)
        pos_score = 0.0
        neg_score = 0.0
        for i, word in enumerate(tokens):
            positive = word in POSITIVE_TERMS or (target_aspect == 'facility' and word in FACILITY_AVAILABILITY_TERMS)
            if not positive and word not in NEGATIVE_TERMS:
                continue

            prefix = i - 1
            weight = 1.0
            if prefix >= 0 and tokens[prefix] in MODIFIER_WEIGHTS:
                weight = MODIFIER_WEIGHTS[tokens[prefix]]
            while prefix >= 0 and tokens[prefix] in MODIFIER_SCOPE:
                prefix -= 1
            negated = prefix >= 0 and tokens[prefix] in NEGATION_TERMS
            if i + 1 < len(tokens) and tokens[i + 1] in MODIFIER_WEIGHTS:
                following = tokens[i + 2:i + 3]
                if not following or following[0] not in SENTIMENT_TERMS:
                    weight = MODIFIER_WEIGHTS[tokens[i + 1]]
            if negated:
                for modifier in tokens[prefix + 1:i]:
                    weight = LEXICON['negated_modifier_weights'].get(modifier, weight)

            bonus = 0.0
            if target_aspect == 'facility' and (
                word in FACILITY_SPEED_TERMS or
                (word == 'banyak' and FACILITY_QUANTITY_TERMS.intersection(tokens)) or
                word in FACILITY_SHORTAGE_TERMS
            ):
                bonus = 1.5
            if target_aspect == 'price' and word in PRICE_BONUS_TERMS:
                bonus = 1.5

            polarity = 'positive' if positive != negated else 'negative'
            base = (1.1 if negated else 1.0) if polarity == 'positive' else 1.2
            contribution = (base + bonus) * weight
            if polarity == 'positive':
                pos_score += contribution
            else:
                neg_score += contribution
            if trace is not None:
                trace['adjustments'].append({
                    'term': word, 'negation': tokens[prefix] if negated else None,
                    'multiplier': weight, 'base': base, 'bonus': bonus,
                    'contribution': contribution, 'polarity': polarity,
                })
        diff = pos_score - neg_score
        total = pos_score + neg_score
        if trace is not None:
            trace.update(positive=pos_score, negative=neg_score, difference=diff, total=total)
        if total == 0:
            return ('neutral', 0.7)
        if diff > 0.3:
            conf = min(0.98, 0.75 + diff / (total + 1.0) * 0.23)
            return ('positive', round(conf, 4))
        elif diff < -0.3:
            conf = min(0.98, 0.75 + abs(diff) / (total + 1.0) * 0.23)
            return ('negative', round(conf, 4))
        else:
            return ('neutral', 0.72)

    def _detect_aspects(self, clause: str) -> set[str]:
        normalized = normalize_clause(clause)
        detected = {
            aspect for aspect, patterns in self.compiled_aspects.items()
            if any(pattern.search(normalized) for pattern in patterns)
        }
        if {'price', 'food_beverage'} <= detected:
            evaluations = set(tokenize_clause(normalized))
            evaluations &= SENTIMENT_TERMS
            if evaluations and evaluations <= PRICE_VALUE_TERMS:
                detected.remove('food_beverage')
        return detected

    def extract_aspects(self, text: str, *, trace=None) -> List[AspectResult]:
        """
        Extracts aspects mentioned in the review text and determines their polarity.
        Returns a list of AspectResult (up to 4, one per detected aspect).
        """
        if not text or not isinstance(text, str):
            return []
        clauses = self._split_into_clauses(text)
        if trace is not None:
            trace.update(clauses=clauses, segments=[])
        aspect_matches: Dict[str, List[Tuple[str, str, float]]] = {a: [] for a in ASPECT_LEXICONS}
        for clause in clauses:
            parts = re.split(r'\b(?:dan|dn)\b', clause, flags=re.IGNORECASE)
            detected = [self._detect_aspects(part) for part in parts]
            if len(parts) > 1 and all(detected) and sum(map(len, detected)) == len(set.union(*detected)):
                segments = zip(parts, detected)
            else:
                segments = [(clause, detected[0] if len(parts) == 1 else self._detect_aspects(clause))]
            for clause, aspects in segments:
                segment = {'text': clause.strip(), 'scores': []} if trace is not None else None
                for aspect in aspects:
                    if segment is None:
                        sentiment, conf = self.analyze_clause_sentiment(clause, aspect)
                    else:
                        detail = {'aspect': aspect}
                        sentiment, conf = self.analyze_clause_sentiment(clause, aspect, trace=detail)
                        detail.update(
                            matches=[match.group() for pattern in self.compiled_aspects[aspect]
                                     for match in pattern.finditer(detail['normalized'])],
                            sentiment=sentiment, confidence=conf,
                        )
                        segment['scores'].append(detail)
                    aspect_matches[aspect].append((clause.strip(), sentiment, conf))
                if segment is not None:
                    segment['scores'].sort(key=lambda score: score['aspect'])
                    if not segment['scores']:
                        normalized = normalize_clause(clause)
                        segment.update(normalized=normalized, tokens=tokenize_clause(normalized))
                    trace['segments'].append(segment)
        results: List[AspectResult] = []
        for aspect, matches in aspect_matches.items():
            if not matches:
                continue
            pos_confs = [c for cl, s, c in matches if s == 'positive']
            neg_confs = [c for cl, s, c in matches if s == 'negative']
            neu_confs = [c for cl, s, c in matches if s == 'neutral']
            if len(pos_confs) > len(neg_confs):
                final_sentiment = 'positive'
                final_conf = max(pos_confs)
            elif len(neg_confs) > len(pos_confs):
                final_sentiment = 'negative'
                final_conf = max(neg_confs)
            elif pos_confs and (not neg_confs):
                final_sentiment = 'positive'
                final_conf = max(pos_confs)
            elif neg_confs and (not pos_confs):
                final_sentiment = 'negative'
                final_conf = max(neg_confs)
            else:
                final_sentiment = 'neutral'
                final_conf = 0.7
            evidence_clause = max(
                (match for match in matches if match[1] == final_sentiment),
                key=lambda match: match[2],
                default=matches[0],
            )[0]
            results.append(AspectResult(aspect=aspect, sentiment=final_sentiment, confidence=final_conf, evidence=evidence_clause))
        return results


async def process_reviews_and_save_to_db(
    db_session: Any,
    limit: Optional[int] = None,
    batch_size: int = 100
) -> Dict[str, int]:
    """
    Reads reviews from the database without aspect_sentiments (or is_processed=False),
    extracts aspects using ABSAPipeline, and inserts into `aspect_sentiments`.
    Updates review `is_processed = True`.
    """
    from sqlalchemy import select
    from app.db.models import AspectEnum, AspectSentiment, Review, SentimentEnum

    pipeline = ABSAPipeline()

    # Query reviews needing ABSA processing
    stmt = (
        select(Review)
        .where(Review.is_processed == False)  # noqa: E712
        .order_by(Review.created_at.asc())
    )
    if limit:
        stmt = stmt.limit(limit)

    result = await db_session.execute(stmt)
    unprocessed_reviews = result.scalars().all()

    total_reviews = len(unprocessed_reviews)
    logger.info(f"Found {total_reviews} reviews to process for ABSA.")

    if total_reviews == 0:
        return {"processed_reviews": 0, "inserted_aspects": 0}

    inserted_aspects_count = 0
    aspect_records = []

    for rev in unprocessed_reviews:
        aspect_results = pipeline.extract_aspects(rev.text or rev.raw_text or "")
        for ar in aspect_results:
            try:
                aspect_enum_val = AspectEnum(ar.aspect)
                sentiment_enum_val = SentimentEnum(ar.sentiment)
            except ValueError:
                continue

            as_row = AspectSentiment(
                id=uuid.uuid4(),
                review_id=rev.id,
                cafe_id=rev.cafe_id,
                aspect=aspect_enum_val,
                sentiment=sentiment_enum_val,
                confidence=float(ar.confidence),
            )
            aspect_records.append(as_row)
            inserted_aspects_count += 1

        rev.is_processed = True

        if len(aspect_records) >= batch_size:
            db_session.add_all(aspect_records)
            await db_session.commit()
            aspect_records = []

    if aspect_records:
        db_session.add_all(aspect_records)
        await db_session.commit()

    await db_session.commit()
    logger.info(
        f"ABSA completed: processed {total_reviews} reviews, inserted {inserted_aspects_count} aspect records."
    )
    return {
        "processed_reviews": total_reviews,
        "inserted_aspects": inserted_aspects_count,
    }
