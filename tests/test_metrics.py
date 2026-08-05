from src.metrics import (
    aggregate,
    is_hit,
    mrr_at_10,
    ndcg_at_3,
    normalise,
    recall_at_k,
)

GOLD = (
    "Amazon may suspend or terminate your account if you fail to comply "
    "with the terms of this agreement, including repeated violations of "
    "the seller code of conduct."
)


def test_normalise_lowercases_and_collapses_whitespace():
    assert normalise("  Hello   World \n\t") == "hello world"


def test_normalise_folds_curly_quotes_to_straight():
    assert normalise("“Refund Fee” means ‘this’.") == '"refund fee" means \'this\'.'


def test_normalise_rejoins_hyphenated_line_break():
    assert normalise("a bi-\nweekly basis") == "a bi-weekly basis"


def test_is_hit_true_across_curly_quote_and_hyphen_break_artifacts():
    chunk = "...to you. “Refund\nAdministration Fee” means the applicable fee, on a bi-\nweekly basis."
    gold = 'Refund Administration Fee" means the applicable fee, on a bi-weekly basis.'
    assert is_hit(chunk, gold) is True


def test_is_hit_true_when_gold_prefix_present():
    chunk = f"Some preamble text. {GOLD} Some trailing text."
    assert is_hit(chunk, GOLD) is True


def test_is_hit_false_when_gold_absent():
    chunk = "This chunk is about something completely unrelated to the gold span."
    assert is_hit(chunk, GOLD) is False


def test_gold_span_at_rank_2_of_3():
    ranked_chunks = [
        "irrelevant chunk about referral fees",
        f"...context... {GOLD} ...more context...",
        "another irrelevant chunk about shipping",
    ]
    assert recall_at_k(ranked_chunks, GOLD, k=1) == 0
    assert recall_at_k(ranked_chunks, GOLD, k=3) == 1
    assert mrr_at_10(ranked_chunks, GOLD) == 0.5


def test_gold_span_not_present_all_zeros():
    ranked_chunks = [
        "irrelevant chunk one",
        "irrelevant chunk two",
        "irrelevant chunk three",
    ]
    assert recall_at_k(ranked_chunks, GOLD, k=1) == 0
    assert recall_at_k(ranked_chunks, GOLD, k=3) == 0
    assert mrr_at_10(ranked_chunks, GOLD) == 0.0


def test_ndcg_at_3_hand_computed():
    # DCG@3 = 2/log2(2) + 3/log2(3) + 0/log2(4) = 3.892789...
    # Ideal DCG@3 ([3,2,0]) = 3/log2(2) + 2/log2(3) + 0/log2(4) = 4.261860...
    # NDCG@3 = 3.892789.../4.261860... = 0.913 (3dp)
    assert round(ndcg_at_3([2, 3, 0], ideal_grades=[3, 2, 0]), 3) == 0.913


def test_ndcg_at_3_fixed_ideal_does_not_reward_a_miss():
    # A miss where the gold chunk was never retrieved but every retrieved
    # chunk happens to be uniformly mediocre (all grade 1) must NOT score
    # NDCG@3 = 1.0 just because sorting [1,1,1] gives back [1,1,1]. Against
    # the true best case for a gold-span query ([3,1,1], IDCG=4.131), it
    # should score well below 1.0.
    ideal = [3, 1, 1]
    assert round(_dcg_for_test(ideal), 3) == 4.131
    score = ndcg_at_3([1, 1, 1], ideal_grades=ideal)
    assert score < 0.6
    assert round(score, 4) == round((1 + 1 / 1.5849625007211562 + 0.5) / 4.130929753571457, 4)


def _dcg_for_test(grades):
    import math

    return sum(g / math.log2(rank + 1) for rank, g in enumerate(grades, start=1))


def test_aggregate_means_across_rows():
    rows = [
        {"r1": 1, "r3": 1, "mrr10": 1.0, "ndcg3": 1.0},
        {"r1": 0, "r3": 1, "mrr10": 0.5, "ndcg3": 0.913},
    ]
    result = aggregate(rows)
    assert result["R@1"] == 0.5
    assert result["R@3"] == 1.0
    assert result["MRR@10"] == 0.75
    assert round(result["NDCG@3"], 4) == round((1.0 + 0.913) / 2, 4)


def test_aggregate_empty_rows():
    assert aggregate([]) == {"R@1": 0.0, "R@3": 0.0, "MRR@10": 0.0, "NDCG@3": 0.0}
