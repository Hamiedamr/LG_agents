from langgraph.graph.state import CompiledStateGraph

def draw_graph(graph: CompiledStateGraph, image_name: str):
    with open(image_name, 'wb') as f:
        f.write(graph.get_graph(xray=True).draw_mermaid_png())
