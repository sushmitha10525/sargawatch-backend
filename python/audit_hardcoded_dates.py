"""
======================================================================
SARGAWATCH STEP 1
PROJECT-WIDE HARD-CODED DATE AUDIT
======================================================================

PURPOSE
-------
Scan project source/configuration files for date-like literals.

IMPORTANT
---------
This script ONLY READS files.

It does NOT:
    - modify files
    - delete files
    - replace dates
    - download data
    - retrain ML
    - change datasets

The goal is to identify possible hard-coded acquisition dates
before environmental integration.
"""

from pathlib import Path
import re


# -------------------------------------------------------------------
# PROJECT ROOT
# -------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# -------------------------------------------------------------------
# FILE TYPES TO INSPECT
# -------------------------------------------------------------------

ALLOWED_EXTENSIONS = {
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".json",
    ".yaml",
    ".yml",
    ".env",
    ".txt",
    ".md",
}


# -------------------------------------------------------------------
# DIRECTORIES TO IGNORE
# -------------------------------------------------------------------

IGNORED_DIRECTORIES = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    ".pytest_cache",
    "dist",
    "build",
}


# -------------------------------------------------------------------
# DATE PATTERNS
# -------------------------------------------------------------------

DATE_PATTERNS = [
    # YYYY-MM-DD
    re.compile(r"\b20\d{2}-\d{2}-\d{2}\b"),

    # YYYY/MM/DD
    re.compile(r"\b20\d{2}/\d{2}/\d{2}\b"),

    # YYYY.MM.DD
    re.compile(r"\b20\d{2}\.\d{2}\.\d{2}\b"),

    # YYYY-MM-DDTHH:MM
    re.compile(
        r"\b20\d{2}-\d{2}-\d{2}"
        r"[T ]"
        r"\d{2}:\d{2}"
        r"(?::\d{2})?"
    ),

    # DD-MM-YYYY
    re.compile(r"\b\d{2}-\d{2}-20\d{2}\b"),

    # DD/MM/YYYY
    re.compile(r"\b\d{2}/\d{2}/20\d{2}\b"),
]


# -------------------------------------------------------------------
# KEYWORDS THAT CAN INDICATE ACQUISITION LOGIC
# -------------------------------------------------------------------

ACQUISITION_KEYWORDS = [
    "start_date",
    "end_date",
    "start_datetime",
    "end_datetime",
    "date",
    "datetime",
    "time",
    "timestamp",
    "observation",
    "acquisition",
    "download",
    "subset",
    "temporal",
    "catalogue",
    "catalog",
]


# -------------------------------------------------------------------
# HELPER
# -------------------------------------------------------------------

def is_ignored(path: Path) -> bool:
    """
    Return True when a path belongs to an ignored directory.
    """
    return any(part in IGNORED_DIRECTORIES for part in path.parts)


def find_dates(line: str):
    """
    Return all date-like strings found in a line.
    """
    found = []

    for pattern in DATE_PATTERNS:
        found.extend(pattern.findall(line))

    # Remove duplicates while preserving order
    return list(dict.fromkeys(found))


def classify_line(line: str) -> str:
    """
    Basic classification.

    This is intentionally conservative.
    It does NOT automatically declare a date dangerous.
    """

    lower = line.lower()

    acquisition_score = 0

    for keyword in ACQUISITION_KEYWORDS:
        if keyword in lower:
            acquisition_score += 1

    if acquisition_score >= 2:
        return "POSSIBLE_ACQUISITION_DATE"

    if any(
        word in lower
        for word in [
            "download",
            "subset",
            "start_date",
            "end_date",
            "start_datetime",
            "end_datetime",
            "observation",
            "catalogue",
            "catalog",
        ]
    ):
        return "REVIEW_ACQUISITION_LOGIC"

    return "DATE_LITERAL_REVIEW"


# -------------------------------------------------------------------
# MAIN AUDIT
# -------------------------------------------------------------------

def main():

    print("=" * 78)
    print("SARGAWATCH STEP 1")
    print("PROJECT-WIDE HARD-CODED DATE AUDIT")
    print("=" * 78)

    print()
    print(f"Project root: {PROJECT_ROOT}")
    print()

    results = []

    scanned_files = 0
    matched_files = 0

    for path in PROJECT_ROOT.rglob("*"):

        if not path.is_file():
            continue

        if is_ignored(path):
            continue

        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue

        scanned_files += 1

        try:
            text = path.read_text(
                encoding="utf-8",
                errors="ignore"
            )
        except Exception as exc:
            print(f"WARNING: Could not read {path}: {exc}")
            continue

        file_matches = []

        for line_number, line in enumerate(
            text.splitlines(),
            start=1
        ):

            dates = find_dates(line)

            if not dates:
                continue

            classification = classify_line(line)

            file_matches.append({
                "line_number": line_number,
                "dates": dates,
                "classification": classification,
                "line": line.strip(),
            })

        if file_matches:

            matched_files += 1

            results.append({
                "path": path,
                "matches": file_matches,
            })


    # ----------------------------------------------------------------
    # REPORT
    # ----------------------------------------------------------------

    print("=" * 78)
    print("AUDIT SUMMARY")
    print("=" * 78)

    print(f"Files scanned : {scanned_files}")
    print(f"Files with dates: {matched_files}")
    print(f"Date matches  : {sum(len(x['matches']) for x in results)}")

    print()

    if not results:

        print("PASS: No date-like literals found.")
        print()
        print("SARGAWATCH_RESULT=DATE_AUDIT_PASS")
        return


    print("=" * 78)
    print("DATE-LIKE LITERALS FOUND")
    print("=" * 78)

    for result in results:

        print()
        print("-" * 78)
        print(f"FILE: {result['path']}")
        print("-" * 78)

        for match in result["matches"]:

            print(
                f"Line {match['line_number']} "
                f"[{match['classification']}]"
            )

            print(
                f"Dates: {', '.join(match['dates'])}"
            )

            print(
                f"Code: {match['line']}"
            )

    print()
    print("=" * 78)
    print("IMPORTANT INTERPRETATION")
    print("=" * 78)

    print(
        "A date found by this audit is NOT automatically unsafe."
    )

    print(
        "Each result must be manually classified as:"
    )

    print(
        "1. SAFE - source-derived/metadata/reporting date"
    )

    print(
        "2. CONFIGURATION - intentional fixed project date"
    )

    print(
        "3. UNSAFE - hard-coded acquisition/subset date"
    )

    print()
    print(
        "No files were modified."
    )

    print()
    print("SARGAWATCH_RESULT=DATE_AUDIT_REVIEW_REQUIRED")


if __name__ == "__main__":
    main()