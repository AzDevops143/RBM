"""Synthetic XML dataset and structural feature extraction.

Three document schemas are generated as real XML strings and parsed with
``xml.etree.ElementTree``:

  0. order   : e-commerce purchase orders (customer, items, totals)
  1. library : book catalogues (books, authors, isbn)
  2. config  : application configuration (services, params, flags)

Features are structural rather than purely lexical: counts of each tag
in a shared vocabulary, attribute counts, maximum nesting depth, number
of elements, and number of attributes. This captures schema shape, which
is what distinguishes XML document types in practice.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import List, Tuple

import numpy as np

CLASS_NAMES = ["order", "library", "config"]

TAG_VOCAB: List[str] = [
    "order", "customer", "name", "email", "items", "item", "sku",
    "quantity", "price", "total", "library", "book", "title", "author",
    "isbn", "year", "genre", "config", "service", "param", "endpoint",
    "timeout", "retries", "enabled", "logging", "level",
]
_TAG_INDEX = {t: i for i, t in enumerate(TAG_VOCAB)}


def _depth(elem: ET.Element) -> int:
    children = list(elem)
    if not children:
        return 1
    return 1 + max(_depth(c) for c in children)


def extract_features(xml_string: str) -> np.ndarray:
    """Fixed-length structural feature vector for one XML document."""
    root = ET.fromstring(xml_string)
    counts = np.zeros(len(TAG_VOCAB))
    n_elements = 0
    n_attributes = 0
    for elem in root.iter():
        n_elements += 1
        n_attributes += len(elem.attrib)
        idx = _TAG_INDEX.get(elem.tag)
        if idx is not None:
            counts[idx] += 1
    extras = np.array([n_elements, n_attributes, _depth(root)], dtype=float)
    return np.concatenate([counts, extras])


def _synth_order(rng: np.random.Generator) -> str:
    n_items = int(rng.integers(1, 6))
    items = "".join(
        f"<item sku='SKU{rng.integers(100, 999)}'>"
        f"<quantity>{rng.integers(1, 9)}</quantity>"
        f"<price>{rng.uniform(5, 200):.2f}</price></item>"
        for _ in range(n_items)
    )
    return (
        f"<order id='{rng.integers(1000, 9999)}'>"
        f"<customer><name>Customer{rng.integers(1, 99)}</name>"
        f"<email>user{rng.integers(1, 99)}@example.com</email></customer>"
        f"<items>{items}</items>"
        f"<total>{rng.uniform(10, 900):.2f}</total></order>"
    )


def _synth_library(rng: np.random.Generator) -> str:
    n_books = int(rng.integers(2, 7))
    books = "".join(
        f"<book><title>Title{rng.integers(1, 99)}</title>"
        f"<author>Author{rng.integers(1, 50)}</author>"
        f"<isbn>978{rng.integers(10**9, 10**10 - 1)}</isbn>"
        f"<year>{rng.integers(1950, 2026)}</year>"
        f"<genre>Genre{rng.integers(1, 8)}</genre></book>"
        for _ in range(n_books)
    )
    return f"<library name='Branch{rng.integers(1, 20)}'>{books}</library>"


def _synth_config(rng: np.random.Generator) -> str:
    n_services = int(rng.integers(1, 5))
    services = "".join(
        f"<service name='svc{rng.integers(1, 30)}'>"
        f"<endpoint>https://api.example.com/v{rng.integers(1, 4)}</endpoint>"
        f"<param><timeout>{rng.integers(1, 60)}</timeout>"
        f"<retries>{rng.integers(0, 5)}</retries></param>"
        f"<enabled>{str(bool(rng.integers(0, 2))).lower()}</enabled></service>"
        for _ in range(n_services)
    )
    return (
        f"<config version='{rng.integers(1, 9)}'>{services}"
        f"<logging><level>INFO</level></logging></config>"
    )


_GENERATORS = [_synth_order, _synth_library, _synth_config]


def make_dataset(n_per_class: int = 80, seed: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Return (X, y): feature matrix and integer labels."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for label, gen in enumerate(_GENERATORS):
        for _ in range(n_per_class):
            X.append(extract_features(gen(rng)))
            y.append(label)
    return np.asarray(X), np.asarray(y)
