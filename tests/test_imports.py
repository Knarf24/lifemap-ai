"""Guards the module structure: the root Python modules must not import each other in a loop.

AI_interact, chat_features and calculator_bridge used to import each other (partly from inside
functions to dodge the loop). The shared profile contract now lives in profile_schema.py.
"""
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def import_graph():
    modules = {p.stem for p in ROOT.glob("*.py")}
    graph = {}
    for path in ROOT.glob("*.py"):
        deps = set()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module in modules:
                deps.add(node.module)
            elif isinstance(node, ast.Import):
                deps |= {alias.name for alias in node.names if alias.name in modules}
        graph[path.stem] = deps
    return graph


def find_cycle(graph):
    state = {}

    def visit(node, path):
        state[node] = "open"
        for dep in sorted(graph.get(node, ())):
            if state.get(dep) == "open":
                return path[path.index(dep):] + [dep]
            if dep not in state:
                found = visit(dep, path + [dep])
                if found:
                    return found
        state[node] = "done"
        return None

    for start in sorted(graph):
        if start not in state:
            found = visit(start, [start])
            if found:
                return found
    return None


class ImportTests(unittest.TestCase):
    def test_no_import_cycles(self):
        cycle = find_cycle(import_graph())
        self.assertIsNone(cycle, "import cycle: " + " -> ".join(cycle or []))

    def test_shared_names_are_the_same_objects(self):
        import AI_interact
        import calculator_bridge
        import chat_features
        import profile_schema
        self.assertIs(AI_interact.LifeNeedsProfile, profile_schema.LifeNeedsProfile)
        self.assertIs(chat_features.LifeNeedsProfile, profile_schema.LifeNeedsProfile)
        self.assertIs(chat_features.clean_profile, profile_schema.clean_profile)
        self.assertIs(calculator_bridge.clean_profile, profile_schema.clean_profile)
        self.assertEqual(chat_features.FIELDS, set(profile_schema.LifeNeedsProfile.model_fields))


if __name__ == "__main__":
    unittest.main()
