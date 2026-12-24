from data.split import make_splits


def test_every_episode_is_in_exactly_one_split():
    splits = make_splits(1000)
    assert {k: len(v) for k, v in splits.items()} == {"train": 900, "val": 50, "test": 50}
    assert sorted(sum(splits.values(), [])) == list(range(1000))


def test_the_split_is_random_but_always_the_same():
    assert make_splits(1000) == make_splits(1000)
    assert max(make_splits(1000)["test"]) - min(make_splits(1000)["test"]) > 500
