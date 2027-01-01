"""The reference pages name every command, option, setting and template there is."""

import argparse
import re
from pathlib import Path

from gradflo import scaffold
from gradflo.cli import build_parser

ROOT = Path(__file__).parents[1]
REFERENCE = ROOT / "docs" / "reference"


def read(name: str) -> str:
    return (REFERENCE / name).read_text(encoding="utf-8")


def parsers(parser: argparse.ArgumentParser, name: str = "gradflo"):
    yield name, parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for word, child in action.choices.items():
                yield from parsers(child, f"{name} {word}")


def test_every_command_and_option_is_in_the_reference():
    page = read("commands.md")
    missing = []
    for name, parser in parsers(build_parser()):
        if name not in page:
            missing.append(name)
        for action in parser._actions:
            missing += [f"{name} {option}" for option in action.option_strings
                        if option not in ("-h", "--help") and f"`{option}" not in page
                        and f"`{name.split()[-1]} {option}" not in page]
    assert not missing


def test_the_reference_has_no_options_that_are_gone():
    real = {option for _, parser in parsers(build_parser())
            for action in parser._actions for option in action.option_strings}
    assert set(re.findall(r"`(?:draft )?(--[a-z-]+)", read("commands.md"))) <= real


def test_every_setting_in_env_example_is_in_the_reference():
    example = (ROOT / "gradflo" / "project" / "env.example").read_text(encoding="utf-8")
    names = re.findall(r"^# ([A-Z_]+)=", example, flags=re.M)
    page = read("settings.md")
    assert names and not [name for name in names if f"`{name}`" not in page]


def test_the_front_page_shows_every_template():
    page = (ROOT / "website" / "index.html").read_text(encoding="utf-8")
    shown = re.findall(r'<a class="card" href="[^"]*/gradflo/templates/([^"/]+)">', page)
    assert sorted(shown) == sorted(scaffold.TEMPLATES)
    count = {4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}[len(shown)]
    assert f"<h2>{count.capitalize()} starter templates</h2>" in page
    assert f"{count} starter templates" in page


def test_every_template_and_its_options_are_in_the_reference():
    page = read("templates.md")
    for template in scaffold.TEMPLATES.values():
        section = re.split(r"^## ", page.split(f"\n## {template.name}\n")[1], flags=re.M)[0]
        script = (scaffold.TEMPLATE_FILES / template.name / template.script).read_text(
            encoding="utf-8")
        options = re.findall(r'add_argument\(\s*(?:"-\w", )?"(--[a-z-]+)"', script)
        assert options and not [o for o in options if f"`{o}`" not in section], template.name
