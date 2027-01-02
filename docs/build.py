# /// script
# requires-python = ">=3.12"
# dependencies = ["markdown-it-py==4.0.0"]
# ///
"""Build the website: website/ as it is, and the documentation under docs/.

    uv run docs/build.py _site

The documentation follows Diátaxis (https://diataxis.fr): tutorials, how-to
guides, reference and explanation, one folder each. A page is a Markdown file
and has to be in NAV. The build stops if one is missing from it, or if a link
or a picture points at something that is not there.
"""

from __future__ import annotations

import html
import re
import shutil
import sys
from pathlib import Path
from urllib.parse import urlsplit

from markdown_it import MarkdownIt

DOCS = Path(__file__).resolve().parent
REPO = DOCS.parent
GITHUB = "https://github.com/nlauchande/gradflo"
NAV = {
    "tutorials": ("Tutorials", ["first-model", "late-flights", "agent-tools"]),
    "how-to": ("How-to guides", [
        "use-your-own-data", "change-your-project", "use-the-control-panel", "compare-prompts",
        "serve-a-model", "share-mlflow", "train-elsewhere", "run-in-containers",
        "deploy-to-sagemaker", "build-a-feature-list", "join-with-feast", "connect-an-agent",
        "grow-a-prompt", "compare-coding-agents", "install-skills", "fix-problems"]),
    "reference": ("Reference", [
        "commands", "settings", "project-files", "templates", "features", "agent-tools"]),
    "explanation": ("Explanation", [
        "how-gradflo-fits-together", "features-and-time", "why-tools-refuse",
        "how-the-nursery-decides", "security"]),
}


class Page:
    def __init__(self, path: Path):
        self.path = path  # relative to docs/, such as tutorials/first-model.md
        self.out = path.with_suffix(".html")
        self.section = path.parts[0] if len(path.parts) > 1 else ""
        self.links: list[str] = []
        self.ids: list[str] = []
        self.contents: list[tuple[str, str]] = []  # the h2 headings
        self.title = self.summary = ""
        self.body = self.render((DOCS / path).read_text(encoding="utf-8"))
        if not self.title:
            sys.exit(f"{path}: the first line has to be a # title.")

    def render(self, text: str) -> str:
        md = MarkdownIt("commonmark").enable("table")
        tokens = md.parse(text)
        for n, token in enumerate(tokens):
            if token.type == "heading_open":
                inline = tokens[n + 1]
                words = "".join(c.content for c in inline.children)
                # The same ids GitHub makes, so that links work in both places.
                slug = re.sub(r"[^\w\- ]", "", words.lower()).replace(" ", "-")
                while slug in self.ids:
                    slug += "-1"
                self.ids.append(slug)
                token.attrSet("id", slug)
                if token.tag == "h1":
                    self.title = words
                elif token.tag == "h2":
                    self.contents.append((slug, words))
            elif token.type == "paragraph_open" and self.title and not self.summary:
                self.summary = "".join(c.content or " " for c in tokens[n + 1].children)
            for child in token.children or ():
                for name in ("href", "src"):
                    if link := child.attrGet(name):
                        self.links.append(link)
                        child.attrSet(name, self.web_link(link))
        md.add_render_rule("fence", fence)
        md.add_render_rule("table_open", lambda *_: '<div class="table"><table>\n')
        md.add_render_rule("table_close", lambda *_: "</table></div>\n")
        return md.renderer.render(tokens, md.options, {})

    def web_link(self, link: str) -> str:
        if urlsplit(link).scheme:
            return link
        return re.sub(r"\.md(?=#|$)", ".html", link)


def fence(self, tokens, n, options, env) -> str:
    token = tokens[n]
    code = f"<pre><code>{html.escape(token.content)}</code></pre>"
    if token.info == "text":  # what a command prints
        return f'<div class="code output">{code}</div>\n'
    copy = '<button type="button" class="copy">Copy</button>'
    return f'<div class="code">{code}{copy}</div>\n'


def check(pages: dict[Path, Page]) -> list[str]:
    """Every link and picture that goes nowhere."""
    problems = []
    for page in pages.values():
        for link in page.links:
            parts = urlsplit(link)
            if parts.scheme:
                if link.startswith(f"{GITHUB}/blob/main/") and not (
                        REPO / link.removeprefix(f"{GITHUB}/blob/main/")).exists():
                    problems.append(f"{page.path}: {link} is not in the repository")
                continue
            target = (DOCS / page.path.parent / parts.path).resolve() if parts.path else DOCS / page.path
            if not target.is_file():
                problems.append(f"{page.path}: {link} does not exist")
                continue
            if target.suffix != ".md":
                continue
            other = pages.get(target.relative_to(DOCS))
            if other is None:
                problems.append(f"{page.path}: {link} is not part of the website")
            elif parts.fragment and parts.fragment not in other.ids:
                problems.append(f"{page.path}: {link} has no such heading")
    return problems


def menu(page: Page, pages: dict[Path, Page], up: str) -> str:
    out = []
    for folder, (name, names) in NAV.items():
        here = ' aria-current="page"' if page.path == Path(folder, "index.md") else ""
        out.append(f'<h2><a href="{up}{folder}/index.html"{here}>{name}</a></h2>\n<ul>')
        for item in names:
            other = pages[Path(folder, f"{item}.md")]
            here = ' aria-current="page"' if other is page else ""
            out.append(f'<li><a href="{up}{other.out.as_posix()}"{here}>'
                       f"{html.escape(other.title)}</a></li>")
        out.append("</ul>")
    return "\n".join(out)


def write(page: Page, pages: dict[Path, Page], template: str, folder: Path) -> None:
    up = "../" * (len(page.path.parts) - 1)
    contents = ""
    if len(page.contents) > 2 and page.path.name != "index.md":
        contents = ('<nav class="contents" aria-label="On this page"><h2>On this page</h2><ul>'
                    + "".join(f'<li><a href="#{i}">{html.escape(t)}</a></li>'
                              for i, t in page.contents) + "</ul></nav>")
    kind = NAV[page.section][0] if page.section else ""
    values = {
        "title": html.escape(page.title), "summary": html.escape(page.summary, quote=True),
        "kind": f'<p class="eyebrow">{kind}</p>' if kind and page.path.name != "index.md" else "",
        "menu": menu(page, pages, up), "contents": contents, "body": page.body,
        "docs": up, "root": f"{up}../",
        "source": f"{GITHUB}/blob/main/docs/{page.path.as_posix()}"}
    text = re.sub(r"\{\{(\w+)\}\}", lambda m: values[m[1]], template)
    target = folder / page.out
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("Say where to put the website: uv run docs/build.py _site")
    site = Path(sys.argv[1]).resolve()
    if site.exists() and not (site / ".nojekyll").is_file() and any(site.iterdir()):
        sys.exit(f"{site} holds something that is not this website. Choose another folder.")

    listed = {Path("index.md")}
    for folder, (_, names) in NAV.items():
        listed |= {Path(folder, "index.md"), *(Path(folder, f"{n}.md") for n in names)}
    there = {Path("index.md")} | {p.relative_to(DOCS) for folder in NAV
                                  for p in (DOCS / folder).glob("*.md")}
    if listed != there:
        sys.exit("NAV in docs/build.py and the files do not match: "
                 + ", ".join(sorted(p.as_posix() for p in listed ^ there)))

    pages = {path: Page(path) for path in sorted(listed)}
    if problems := check(pages):
        sys.exit("\n".join(problems))

    shutil.rmtree(site, ignore_errors=True)
    shutil.copytree(REPO / "website", site, ignore=shutil.ignore_patterns("docs.template.html"))
    template = (REPO / "website" / "docs.template.html").read_text(encoding="utf-8")
    for page in pages.values():
        write(page, pages, template, site / "docs")
    shutil.copytree(DOCS / "images", site / "docs" / "images")
    print(f"{len(pages)} pages of documentation in {site / 'docs'}")


if __name__ == "__main__":
    main()
