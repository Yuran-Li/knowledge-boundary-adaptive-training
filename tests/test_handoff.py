import tempfile, unittest
from unittest.mock import patch
from src.kbat import handoff as h


class Contract(unittest.TestCase):
    def test_base(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            h, "validate_base", return_value=tmp
        ):
            p = h.Path(tmp) / "ref.json"
            m = h.export(
                p,
                adapter=None,
                run_id="zero",
                method_id="base",
                steps=None,
                config_sha=None,
                source="unit",
            )
            self.assertEqual(h.consume(p)["manifest_sha"], m["manifest_sha"])
            for key, value, why in [
                ("kind", "other", "kind"),
                ("schema", 2, "schema"),
                ("steps", 1, "base fields"),
                ("base", {}, "incompatible"),
            ]:
                with self.assertRaisesRegex(ValueError, why):
                    h.resolve(p, h.read(p) | {key: value})
