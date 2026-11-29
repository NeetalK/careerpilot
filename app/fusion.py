RRF_K = 60


def fuse(vector_items: list[dict], keyword_items: list[dict]) -> list[dict]:
    """Merge two ranked lists with Reciprocal Rank Fusion. Items must have an 'id'."""
    merged: dict[int, dict] = {}

    def add(items: list[dict], rank_name: str):
        for rank, item in enumerate(items, start=1):
            entry = merged.setdefault(
                item["id"],
                {**item, "vector_rank": None, "keyword_rank": None, "score": 0.0},
            )
            entry[rank_name] = rank
            entry["score"] += 1 / (RRF_K + rank)

    add(vector_items, "vector_rank")
    add(keyword_items, "keyword_rank")
    return sorted(merged.values(), key=lambda entry: entry["score"], reverse=True)