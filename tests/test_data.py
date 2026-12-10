from src.data import EXCLUDED, feature_columns, load_dataset, split_xy


def test_split_sizes_match_the_published_split():
    train, test = load_dataset()
    assert len(train) == 32561
    assert len(test) == 16281


def test_missing_markers_and_label_dots_are_gone():
    train, test = load_dataset()
    for frame in (train, test):
        assert not (frame.select_dtypes(object) == "?").any().any()
        assert set(frame["income"].unique()) == {"<=50K", ">50K"}
    assert train["workclass"].isna().sum() > 0


def test_features_leave_out_protected_columns():
    train, _ = load_dataset()
    features, target = split_xy(train)
    for column in EXCLUDED:
        assert column not in features.columns
    assert target.isin([0, 1]).all()
    assert abs(target.mean() - 0.24) < 0.02


def test_engineered_features_are_there():
    train, _ = load_dataset()
    numeric, categorical = feature_columns()
    assert "has_capital_gain" in numeric
    assert "hours_band" in categorical
    assert set(train["hours_band"].unique()) <= {"part_time", "short_week", "full_time", "long_week", "very_long"}
