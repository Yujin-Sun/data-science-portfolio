import importlib.util
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("publication", ROOT / "tools/check_publication.py")
publication = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publication)


class PublicationRegressionTests(unittest.TestCase):
    def test_driver_url_in_adjacent_string_literals_is_detected(self):
        scheme = "postgresql" + "+psycopg"
        account = "demo"
        fragment = "example"
        source = f'connection = (\n"{scheme}://"\n"{account}:{fragment}@localhost/test"\n)'
        values = publication.inspection_texts(source, ".py")
        self.assertTrue(any(publication.TOKEN_PATTERNS["credential URL"].search(v) for v in values))

    def test_escaped_notebook_source_is_inspected_after_decoding(self):
        field = "_".join(["api", "key"])
        source = f'{field} = "example-credential"'
        notebook = {"cells": [{"cell_type": "code", "source": [source]}]}
        values = publication.inspection_texts(json.dumps(notebook), ".ipynb")
        self.assertTrue(any(publication.TOKEN_PATTERNS["credential literal"].search(v) for v in values))

    def test_environment_lookup_does_not_look_like_a_literal_credential(self):
        source = 'connection = os.environ["PGVECTOR_CONNECTION"]'
        values = publication.inspection_texts(source, ".py")
        self.assertFalse(any(p.search(v) for p in publication.TOKEN_PATTERNS.values() for v in values))


if __name__ == "__main__":
    unittest.main()
