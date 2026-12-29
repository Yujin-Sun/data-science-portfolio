"""Synthetic RDF graph and fixed SPARQL query, with no external data or model."""
from rdflib import Graph, Literal, Namespace, RDF, URIRef

EX = Namespace('https://example.org/library/')


def build_demo_graph():
    graph = Graph()
    for identifier, title, topic in (
        ('book1', 'Graph Basics', 'graphs'),
        ('book2', 'Data Notes', 'data'),
        ('book3', 'RDF Practice', 'graphs'),
    ):
        subject = EX[identifier]
        graph.add((subject, RDF.type, EX.Book))
        graph.add((subject, EX.title, Literal(title)))
        graph.add((subject, EX.topic, EX[topic]))
    return graph


def titles_for_topic(graph, topic):
    """Use a fixed query and a bound RDF term rather than assembling query text."""
    if not isinstance(topic, URIRef):
        raise TypeError('topic must be an RDF URIRef')
    query = '''
        SELECT ?title WHERE {
            ?book a <https://example.org/library/Book> ;
                  <https://example.org/library/title> ?title ;
                  <https://example.org/library/topic> ?topic .
        }
        ORDER BY ?title
    '''
    return [str(row.title) for row in graph.query(query, initBindings={'topic': topic})]
