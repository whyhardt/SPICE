"""The package knows nothing about the paper, and the paper's shared code names no study."""

import io
import re
import tokenize
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'weinhardt2026'
STUDIES = sorted(folder.name for folder in (PAPER / 'studies').iterdir() if re.fullmatch(r'[a-z]+\d{4}[a-z]?', folder.name))


def mentions(files: Iterable[Path], pattern: str) -> list[str]:
    """Search files for a pattern.

    Args:
        files (Iterable[Path]): Files to search.
        pattern (str): Regular expression.

    Returns:
        mentions (list[str], one per matching line): 'file:line'.
    """
    return [f'{path.relative_to(ROOT)}:{number}' for path in files
            for number, line in enumerate(path.read_text().splitlines(), start=1) if re.search(pattern, line)]


def code_only(path: Path) -> str:
    """Text of a file without docstrings and comments, which may name a study as an example.

    Args:
        path (Path): Python file.

    Returns:
        code (str): Remaining tokens, one per line.
    """
    tokens = tokenize.generate_tokens(io.StringIO(path.read_text()).readline)
    return '\n'.join(token.string for token in tokens if token.type != tokenize.COMMENT and not token.string.startswith(('"""', "'''")))


def test_studies_were_found():
    """The names of the studies can be read (otherwise the other tests would pass without a check).

    Raises:
        AssertionError: If no study is found.
    """
    assert STUDIES


def test_package_does_not_mention_the_paper():
    """The package `spice` names neither the paper's folder nor a study.

    Raises:
        AssertionError: If a file does.
    """
    assert mentions((ROOT / 'spice').rglob('*.py'), '|'.join(['weinhardt2026', *STUDIES])) == []


def test_shared_paper_code_names_no_study():
    """Runners and shared code of the paper name no study.

    Raises:
        AssertionError: If a file does.
    """
    files = [*(PAPER / 'analysis').rglob('*.py'), *(PAPER / 'utils').rglob('*.py'), *PAPER.glob('run*.py')]
    assert [str(path.relative_to(ROOT)) for path in files if re.search('|'.join(STUDIES), code_only(path))] == []
