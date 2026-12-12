"""Print the node catalog as JSON: ``python -m magic_agents.registry [--compact] [--events]``.

``--events`` prints the JSON Schema of the run events instead (magic_agents.events).
"""
import argparse
import sys

from magic_agents.registry.catalog import catalog_json


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m magic_agents.registry', description=__doc__)
    parser.add_argument('--compact', action='store_true', help='one line instead of indented JSON')
    parser.add_argument('--events', action='store_true', help='the JSON Schema of the run events')
    args = parser.parse_args(argv)
    indent = None if args.compact else 2
    if args.events:
        import json
        from magic_agents.events import run_events_schema
        sys.stdout.write(json.dumps(run_events_schema(), indent=indent, ensure_ascii=False) + '\n')
        return 0
    sys.stdout.write(catalog_json(indent=indent) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
