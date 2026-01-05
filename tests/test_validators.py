"""
Tests for validation utilities
"""
import pytest
from utils.validators import validate_dataset, validate_features, validate_jsonl_file


def test_validate_dataset_valid():
    """Test validation of valid dataset"""
    dataset = {
        "pairs": [
            {
                "listing_a": {"listing_id": "a1"},
                "listing_b": {"listing_id": "b1"},
                "label": "duplicate"
            }
        ]
    }
    is_valid, error = validate_dataset(dataset)
    assert is_valid
    assert error is None


def test_validate_dataset_invalid_label():
    """Test validation of dataset with invalid label"""
    dataset = {
        "pairs": [
            {
                "listing_a": {"listing_id": "a1"},
                "listing_b": {"listing_id": "b1"},
                "label": "invalid_label"
            }
        ]
    }
    is_valid, error = validate_dataset(dataset)
    assert not is_valid
    assert "invalid label" in error.lower()


def test_validate_features_valid():
    """Test validation of valid features"""
    features = [
        {
            "pair_id": "p1",
            "listing_a_id": "a1",
            "listing_b_id": "b1",
            "label": "duplicate"
        }
    ]
    is_valid, error = validate_features(features)
    assert is_valid
    assert error is None

