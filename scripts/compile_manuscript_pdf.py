from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEX = ROOT / "submission" / "jbhi_manuscript.tex"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compile the submission manuscript PDF without requiring latexmk.")
    parser.add_argument("--tex", default=str(DEFAULT_TEX))
    parser.add_argument("--output-json", default=None)
    return parser.parse_args()


def run(command: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )


def requires_bibtex(aux_path: Path) -> bool:
    if not aux_path.exists():
        return False
    text = aux_path.read_text(encoding="utf-8", errors="ignore")
    return "\\bibdata" in text


def main() -> int:
    args = parse_args()
    tex_path = Path(args.tex).resolve()
    if not tex_path.exists():
        raise FileNotFoundError(f"TeX file not found: {tex_path}")
    workdir = tex_path.parent
    tex_name = tex_path.name
    stem = tex_path.stem
    pdflatex = shutil.which("pdflatex")
    if not pdflatex:
        raise RuntimeError("pdflatex is not available on PATH.")

    commands: list[list[str]] = [
        [pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex_name],
    ]
    logs: list[dict[str, object]] = []
    first = run(commands[0], workdir)
    logs.append({"command": commands[0], "returncode": first.returncode, "stdout": first.stdout})
    if first.returncode != 0:
        print(first.stdout)
        return first.returncode

    if requires_bibtex(workdir / f"{stem}.aux"):
        bibtex = shutil.which("bibtex")
        if not bibtex:
            raise RuntimeError("The manuscript requires BibTeX, but bibtex is not available on PATH.")
        bib = run([bibtex, stem], workdir)
        logs.append({"command": [bibtex, stem], "returncode": bib.returncode, "stdout": bib.stdout})
        if bib.returncode != 0:
            print(bib.stdout)
            return bib.returncode

    for _ in range(2):
        completed = run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex_name], workdir)
        logs.append(
            {
                "command": [pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex_name],
                "returncode": completed.returncode,
                "stdout": completed.stdout,
            }
        )
        if completed.returncode != 0:
            print(completed.stdout)
            return completed.returncode

    pdf_path = workdir / f"{stem}.pdf"
    payload = {
        "tex": str(tex_path),
        "pdf": str(pdf_path),
        "compiled": pdf_path.exists(),
        "compiler": pdflatex,
        "passes": len(logs),
    }
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if pdf_path.exists() else 1


if __name__ == "__main__":
    raise SystemExit(main())
