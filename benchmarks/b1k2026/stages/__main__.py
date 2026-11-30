"""Read-only registry and plan inspection: python -m benchmarks.b1k2026.stages."""
import argparse
import json
from . import StageRegistry, training_anchors, evaluation_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry")
    parser.add_argument("command", choices=("options", "train", "eval"))
    parser.add_argument("--stage", action="append", default=[])
    parser.add_argument("--episode", type=int)
    parser.add_argument("--execution", choices=("continuous", "independent"), default="continuous")
    parser.add_argument("--language", choices=("task", "skill"), default="task")
    parser.add_argument("--valid-length", type=int)
    parser.add_argument("--action-offset", type=int, action="append", default=[])
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    registry = StageRegistry.load(args.registry)
    if args.command == "options":
        result = registry.options()
    else:
        selection = registry.select(args.stage or list(registry.ids),
                                    execution=args.execution, language=args.language)
        if args.command == "eval":
            result = evaluation_plan(registry, selection, args.episode)
        else:
            if args.episode is None or args.valid_length is None:
                parser.error("train requires --episode and --valid-length")
            anchors = training_anchors(registry, selection, args.episode,
                                       valid_length=args.valid_length,
                                       action_offsets=args.action_offset, stride=args.stride)
            result = {"count": len(anchors), "anchors": list(anchors),
                      "registry_sha256": registry.sha256}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
