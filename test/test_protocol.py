import json
import unittest

from slitlamp.protocol import CHINESE_TO_ENGLISH, canonical_labels, parse_response


def example(choices):
    return {
        "selected_labels": choices,
        "confidence": {label: 0.5 for label in choices},
        "brief_evidence": {label: "示例依据" for label in choices},
        "image_quality": "可判读",
    }


class ResponseProtocolTests(unittest.TestCase):
    def test_boundary_selections(self):
        for choices in ([], ["正常"], ["白内障", "倒睫", "结膜充血", "睑裂斑"]):
            with self.subTest(choices=choices):
                payload = example(choices)
                parsed = parse_response(json.dumps(payload))
                self.assertEqual(parsed["selected_labels"], [CHINESE_TO_ENGLISH[c] for c in choices])
                self.assertEqual(list(parsed["confidence"]), parsed["selected_labels"])
                self.assertEqual(list(parsed["brief_evidence"]), parsed["selected_labels"])

    def test_invalid_selections_rejected_as_submitted(self):
        for choices in (
            "Cataract", None, ["白内障", "倒睫", "结膜充血", "睑裂斑", "结膜炎"],
            ["Normal", "倒睫"], ["白内障", "Cataract"], ["unknown"], [{}],
        ):
            with self.subTest(choices=choices), self.assertRaises(ValueError):
                canonical_labels(choices)

    def test_over_limit_cannot_be_parsed_as_four(self):
        response = example(["白内障", "倒睫", "结膜充血", "睑裂斑", "结膜炎"])
        with self.assertRaises(ValueError):
            parse_response(json.dumps(response))

    def test_canonical_language_for_model_only(self):
        for alias in ("corneal scar", "角膜白斑", "角膜瘢痕", "Corneal opacity / scar"):
            with self.subTest(alias=alias):
                self.assertEqual(canonical_labels([alias]), ["Corneal opacity/scar"])
                with self.assertRaises(ValueError):
                    parse_response(json.dumps(example([alias])))

    def test_quality_confidence_evidence_schema(self):
        for field, value in (
            ("image_quality", "unknown"),
            ("confidence", {"正常": True}),
            ("confidence", {"正常": 1.2}),
            ("confidence", {"正常": float("nan")}),
            ("confidence", {}),
            ("brief_evidence", {"正常": ""}),
            ("brief_evidence", {"正常": "字" * 31}),
            ("brief_evidence", {"白内障": "描述"}),
        ):
            response = example(["正常"])
            response[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                parse_response(json.dumps(response))

    def test_invalid_json_rejected(self):
        for text in ('{"selected_labels":[],"selected_labels":[]}', "[]", "{}", "```json\n{}\n```"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_response(text)
