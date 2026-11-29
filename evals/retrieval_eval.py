import asyncio
import json
from pathlib import Path

from app.config import CHUNK_OVERLAP, CHUNK_WORDS, MAX_DISTANCE, TOP_K
from app.rag import is_relevant, retrieve

CASES_FILE = Path(__file__).with_name("retrieval_cases.json")
MODES = ("vector", "keyword", "hybrid")


def first_hit(items: list[dict], phrase: str):
    """Position (1, 2, 3 ...) of the first chunk that contains the phrase, or None."""
    for position, item in enumerate(items[:TOP_K], start=1):
        if phrase.lower() in item["content"].lower():
            return position
    return None


def what_each_mode_would_send(found: dict) -> dict:
    """The chunks each method would hand to the model."""
    return {
        "vector": [i for i in found["vector"] if i["distance"] <= MAX_DISTANCE],
        "keyword": found["keyword"],
        "hybrid": [i for i in found["fused"] if is_relevant(i)],
    }


async def main():
    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    hits = {mode: 0 for mode in MODES}
    reciprocal = {mode: 0.0 for mode in MODES}
    answerable = 0
    refusals_total = 0
    refusals_ok = 0

    for case in cases:
        found = await retrieve(case["question"])
        sent = what_each_mode_would_send(found)
        phrase = case["expected_contains"]

        if phrase is None:
            refusals_total += 1
            wrongly_answers = len(sent["hybrid"]) > 0
            refusals_ok += not wrongly_answers
            nearest = found["vector"][0]["distance"] if found["vector"] else None
            status = "WRONGLY ANSWERED" if wrongly_answers else "refused (good)"
            print(f"[refusal] {case['question'][:45]:<45} {status}  nearest distance={nearest}")
            continue

        answerable += 1
        line = []
        for mode in MODES:
            position = first_hit(sent[mode], phrase)
            if position:
                hits[mode] += 1
                reciprocal[mode] += 1 / position
            line.append(f"{mode}={position or 'miss'}")
        print(f"[answer ] {case['question'][:45]:<45} {'  '.join(line)}")

    print(f"\nSettings: chunk={CHUNK_WORDS} words, overlap={CHUNK_OVERLAP}, "
          f"top_k={TOP_K}, max_distance={MAX_DISTANCE}")
    print(f"\n{'mode':<10}{'recall@' + str(TOP_K):<12}{'MRR':<8}")
    for mode in MODES:
        recall = hits[mode] / answerable if answerable else 0
        mrr = reciprocal[mode] / answerable if answerable else 0
        print(f"{mode:<10}{recall:<12.2f}{mrr:<8.2f}")
    print(f"\nRefusals handled correctly: {refusals_ok}/{refusals_total}")


asyncio.run(main())