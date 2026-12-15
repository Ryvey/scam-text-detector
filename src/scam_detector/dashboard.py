"""Build the public score viewer without training weights, vocabulary or SMS bodies."""
import json
from .evaluate import ROOT
from .study import collect


def main():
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
    for asset in ("style.css", "dashboard.js"):
        template = template.replace("/*" + asset + "*/", (web / asset).read_text(encoding="utf-8"))
    scores = json.dumps(study, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    (ROOT / "ScamScope.html").write_text(template.replace("STUDY_DATA", scores),
                                         encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
