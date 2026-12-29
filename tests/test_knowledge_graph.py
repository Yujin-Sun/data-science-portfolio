import importlib.util
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / 'analysis' / 'knowledge_graph.py'
spec = importlib.util.spec_from_file_location('knowledge_graph', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class KnowledgeGraphTests(unittest.TestCase):
    def test_topic_selection_and_order(self):
        graph = module.build_demo_graph()
        self.assertEqual(module.titles_for_topic(graph, module.EX.graphs), ['Graph Basics', 'RDF Practice'])
        self.assertEqual(module.titles_for_topic(graph, module.EX.data), ['Data Notes'])
        self.assertEqual(module.titles_for_topic(graph, module.EX.missing), [])

    def test_topic_must_be_rdf_term(self):
        with self.assertRaises(TypeError):
            module.titles_for_topic(module.build_demo_graph(), 'graphs')


if __name__ == '__main__':
    unittest.main()
