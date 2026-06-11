"""Tests for dataset generators and feature extractors."""

import numpy as np
import pytest

from rbm_classifier.data import audio, text, video, xml_data


@pytest.mark.parametrize(
    "module", [audio, video, xml_data, text], ids=["audio", "video", "xml", "text"]
)
def test_dataset_shapes_and_labels(module):
    X, y = module.make_dataset(n_per_class=10)
    n_classes = len(module.CLASS_NAMES)
    assert X.shape[0] == 10 * n_classes
    assert X.ndim == 2
    assert set(np.unique(y)) == set(range(n_classes))
    assert np.all(np.isfinite(X))


@pytest.mark.parametrize(
    "module", [audio, video, xml_data, text], ids=["audio", "video", "xml", "text"]
)
def test_dataset_reproducible(module):
    X1, y1 = module.make_dataset(n_per_class=5, seed=9)
    X2, y2 = module.make_dataset(n_per_class=5, seed=9)
    assert np.allclose(X1, X2)
    assert np.array_equal(y1, y2)


def test_audio_feature_length():
    rng = np.random.default_rng(0)
    wave = rng.normal(size=8000)
    feats = audio.extract_features(wave, n_bands=48)
    assert feats.shape == (96,)  # mean + std per band


def test_video_feature_length():
    clip = np.zeros((video.FRAMES, video.HEIGHT, video.WIDTH))
    feats = video.extract_features(clip)
    assert feats.shape == (8 * 8 + 8 * 8 + video.FRAMES - 1,)


def test_xml_features_parse_real_xml():
    doc = "<order id='1'><customer><name>A</name></customer><total>5</total></order>"
    feats = xml_data.extract_features(doc)
    assert feats.shape == (len(xml_data.TAG_VOCAB) + 3,)
    assert feats[xml_data.TAG_VOCAB.index("order")] == 1
    assert feats[xml_data.TAG_VOCAB.index("customer")] == 1
    assert feats[-1] == 3  # depth: order > customer > name


def test_xml_invalid_document_raises():
    with pytest.raises(Exception):
        xml_data.extract_features("<order><unclosed></order>")


def test_text_features_normalised():
    feats = text.extract_features("market market stock the the")
    assert feats.shape == (len(text.VOCAB),)
    assert feats.sum() == pytest.approx(1.0)


def test_text_empty_document_is_zero_vector():
    feats = text.extract_features("zzz qqq 123")  # nothing in vocab
    assert feats.sum() == 0.0
