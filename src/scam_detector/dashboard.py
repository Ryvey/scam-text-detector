"""Build the public score viewer without training weights, vocabulary or SMS bodies."""
import argparse
import json
import re
from pathlib import Path
from .evaluate import ROOT
from .study import collect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-origin", help="Verified HTTPS Render origin for the GitHub Pages build")
    parser.add_argument("--output", type=Path, default=ROOT / "ScamScope.html")
    args = parser.parse_args()
    if args.api_origin and not re.fullmatch(r"https://[a-z0-9-]+[.]onrender[.]com", args.api_origin):
        parser.error("Use the exact HTTPS origin of the deployed Render service.")
    study = collect()
    # The five short, redacted scenario descriptions live in the frontend.
    # No user-supplied text belongs in the downloadable results.
    for record in study["records"]:
        if set(record) - {"id", "label", "category", "scores", "after"}:
            raise ValueError("Unexpected field in public case data")
    if any(not key.removesuffix("_edited").isdecimal() for key in study["cases"]):
        raise ValueError("Case keys must be numeric IDs")
    web = ROOT / "web"
    template = (web / "index.html").read_text(encoding="utf-8")
    if args.api_origin:
        meta = f'<meta name="scamscope-api" content="{args.api_origin}">'
        template = template.replace("</head>", meta + "\n</head>")
    for asset in ("style.css", "dashboard.js"):
        template = template.replace("/*" + asset + "*/", (web / asset).read_text(encoding="utf-8"))
    scores = json.dumps(study, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    args.output.write_text(template.replace("STUDY_DATA", scores),
                                         encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
