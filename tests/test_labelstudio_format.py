from __future__ import annotations

import pytest

from model.dataset.id_templates import generate as generate_ids
from model.dataset.labelstudio.labelstudio_format import convert_sample_to_labelstudio
from model.dataset.synthetic_negatives import generate as generate_negatives


def _spans(sample: dict) -> list[tuple[int, int, str, str]]:
    converted = convert_sample_to_labelstudio(sample)
    out = []
    for item in converted["predictions"][0]["result"]:
        value = item.get("value")
        if value and value.get("labels"):
            out.append(
                (value["start"], value["end"], value["labels"][0], value["text"])
            )
    return sorted(out)


def test_repeated_name_is_labelled_at_every_occurrence():
    text = "Anna Müller hat angerufen. Frau Müller bittet um Rückruf. Grüße, Anna"
    spans = _spans(
        {
            "text": text,
            "privacy_mask": [
                {"value": "Anna", "label": "FIRSTNAME"},
                {"value": "Müller", "label": "SURNAME"},
            ],
        }
    )
    assert [(text[s:e], lbl) for s, e, lbl, _ in spans] == [
        ("Anna", "FIRSTNAME"),
        ("Müller", "SURNAME"),
        ("Müller", "SURNAME"),
        ("Anna", "FIRSTNAME"),
    ]


def test_repeat_inside_longer_word_is_not_labelled():
    text = "Herr Berg wohnt in Bergheim. Berg"
    spans = _spans(
        {"text": text, "privacy_mask": [{"value": "Berg", "label": "SURNAME"}]}
    )
    assert [s for s, _, _, _ in spans] == [5, 29]


def test_short_numbers_are_not_repeated():
    text = "Hauptstraße 12, Termin am 12. März"
    spans = _spans(
        {
            "text": text,
            "privacy_mask": [
                {"value": "Hauptstraße", "label": "STREET"},
                {"value": "12", "label": "BUILDINGNUM"},
            ],
        }
    )
    assert [(text[s:e], lbl) for s, e, lbl, _ in spans] == [
        ("Hauptstraße", "STREET"),
        ("12", "BUILDINGNUM"),
    ]


def test_given_offsets_are_used():
    text = "Kopie an 4711, Kundennummer 4711"
    spans = _spans(
        {
            "text": text,
            "privacy_mask": [
                {"value": "4711", "label": "ZIP", "start": 28, "end": 32},
            ],
        }
    )
    assert spans == [(28, 32, "ZIP", "4711")]


def test_wrong_offsets_fall_back_to_search():
    text = "Ich heiße Jonas."
    spans = _spans(
        {
            "text": text,
            "privacy_mask": [
                {"value": "Jonas", "label": "FIRSTNAME", "start": 0, "end": 5}
            ],
        }
    )
    assert spans == [(10, 15, "FIRSTNAME", "Jonas")]


def test_repeat_overlapping_a_labelled_value_is_skipped():
    text = "Müller GmbH, Ansprechpartnerin Frau Müller"
    spans = _spans(
        {
            "text": text,
            "privacy_mask": [
                {"value": "Müller GmbH", "label": "COMPANYNAME"},
                {"value": "Müller", "label": "SURNAME", "start": 36, "end": 42},
            ],
        }
    )
    assert [(text[s:e], lbl) for s, e, lbl, _ in spans] == [
        ("Müller GmbH", "COMPANYNAME"),
        ("Müller", "SURNAME"),
    ]


def test_pii_free_rows_are_kept_only_when_marked():
    from model.src.preprocessing import DatasetProcessor

    convert = DatasetProcessor.convert_labelstudio_to_training_format
    empty = {"predictions": [{"result": []}]}
    marked = {"data": {"text": "Termin am 12.03.", "pii_free": True}, **empty}
    unmarked = {"data": {"text": "Termin am 12.03."}, **empty}

    assert convert(marked, "a.json") == {
        "text": "Termin am 12.03.",
        "privacy_mask": [],
        "language": None,
        "country": None,
        "source": None,
    }
    assert convert(unmarked, "b.json") is None


def test_longer_value_wins_over_a_nested_one_without_offsets():
    text = "Anna-Lena und Lena kommen."
    spans = _spans(
        {
            "text": text,
            "privacy_mask": [
                {"value": "Lena", "label": "FIRSTNAME"},
                {"value": "Anna-Lena", "label": "FIRSTNAME"},
            ],
        }
    )
    assert [(s, e, v) for s, e, _, v in spans] == [
        (0, 9, "Anna-Lena"),
        (14, 18, "Lena"),
    ]


def test_fallback_search_does_not_label_inside_a_labelled_value():
    text = "Anna-Lena kommt."
    spans = _spans(
        {
            "text": text,
            "privacy_mask": [
                {"value": "Anna-Lena", "label": "FIRSTNAME"},
                {"value": "Lena", "label": "FIRSTNAME"},
            ],
        }
    )
    assert spans == [(0, 9, "FIRSTNAME", "Anna-Lena")]


def test_nested_value_does_not_take_a_repeat_of_the_longer_one():
    text = "Anna-Lena kommt. Anna-Lena geht. Lena bleibt."
    spans = _spans(
        {
            "text": text,
            "privacy_mask": [
                {"value": "Anna-Lena", "label": "FIRSTNAME"},
                {"value": "Lena", "label": "FIRSTNAME"},
            ],
        }
    )
    assert [(s, e, v) for s, e, _, v in spans] == [
        (0, 9, "Anna-Lena"),
        (17, 26, "Anna-Lena"),
        (33, 37, "Lena"),
    ]


def test_nested_value_with_offsets_does_not_split_a_longer_one():
    text = "Jonas Koch kommt."
    spans = _spans(
        {
            "text": text,
            "privacy_mask": [
                {"value": "Jonas", "label": "FIRSTNAME", "start": 0, "end": 5},
                {"value": "Jonas Koch", "label": "NAME"},
            ],
        }
    )
    assert spans == [(0, 10, "NAME", "Jonas Koch")]


def test_repeats_are_not_labelled_when_the_row_turns_them_off():
    text = "Herr Koch dankt dem Koch der Kantine."
    spans = _spans(
        {
            "text": text,
            "privacy_mask": [
                {"value": "Koch", "label": "SURNAME", "start": 5, "end": 9}
            ],
            "label_repeats": False,
        }
    )
    assert spans == [(5, 9, "SURNAME", "Koch")]


@pytest.mark.parametrize("generate", [generate_negatives, generate_ids])
def test_generator_rows_get_no_extra_labels(generate):
    for row in generate(5000, seed=13):
        expected = [
            (m["start"], m["end"], m["label"], m["value"]) for m in row["privacy_mask"]
        ]
        assert _spans(row) == sorted(expected)
