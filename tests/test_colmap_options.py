import run_colmap as rc


def test_profile_options_checked_against_help(monkeypatch):
    rc._help_cache.clear()
    rc._help_cache["feature_extractor"] = ("  --SiftExtraction.first_octave arg\n  --SiftExtraction.peak_threshold arg\n"
                                           "  --SiftExtraction.max_num_features arg\n  --SiftExtraction.domain_size_pooling arg\n")
    rc._help_cache["mapper"] = "  --Mapper.init_min_num_inliers arg\n  --Mapper.init_min_tri_angle arg\n"
    applied = {}
    fe = rc.profile_args("colmap", "feature_extractor", rc.PROFILES["low_texture"]["feature_extractor"], applied)
    assert "--SiftExtraction.first_octave" in fe and "-1" in fe
    assert "--SiftExtraction.estimate_affine_shape" not in fe          # not in this help text: skipped
    mp = rc.profile_args("colmap", "mapper", rc.PROFILES["low_texture"]["mapper"], applied)
    assert mp == ["--Mapper.init_min_num_inliers", "50", "--Mapper.init_min_tri_angle", "8"]
    # COLMAP 3.11+ renamed SiftExtraction -> FeatureExtraction
    rc._help_cache["feature_extractor"] = "  --FeatureExtraction.peak_threshold arg\n"
    fe = rc.profile_args("colmap", "feature_extractor", {"SiftExtraction.peak_threshold": "0.004"}, applied)
    assert fe == ["--FeatureExtraction.peak_threshold", "0.004"]
    rc._help_cache.clear()
