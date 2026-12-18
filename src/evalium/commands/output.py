"""Write CLI reports exactly once or print them when no output path is provided."""
import json


def emit_report(path, report):
    if path:
        with path.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    else:
        print(json.dumps(report, indent=2))
    return 0
