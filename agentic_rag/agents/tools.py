"""Tools the agents can use.

Table statistics tool: a small LLM is unreliable at comparing or adding numbers
(Qwen 1.5B once answered "East" when West had the highest sales). This tool
computes the numbers exactly with pandas and gives the results to the writer
as an extra passage, so the LLM only has to read them.
"""

import re

import pandas as pd

# Words that suggest the question needs a calculation over a table.
CALCULATION_WORDS = {
    "average", "avg", "mean", "total", "sum", "highest", "lowest", "maximum",
    "minimum", "max", "min", "most", "least", "best", "worst", "largest",
    "smallest", "biggest", "top", "bottom", "count", "rank", "compare",
}  # fmt: skip

# A counting question ("How many transactions contain tea?") uses the table tool
# only if one of its words is found in a table: "How many days off do I get?" about
# a policy document must not bring in the statistics of an unrelated table.
COUNT_QUESTION = re.compile(r"\bhow many\b|\bnumber of\b", re.IGNORECASE)

# Common words never counted as values ("How many rows contain the word tea?").
COUNT_IGNORED_WORDS = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "for", "by", "with",
    "is", "are", "was", "were", "be", "do", "does", "did", "has", "have", "had",
    "how", "many", "much", "what", "which", "who", "where", "when", "there",
    "this", "that", "these", "those", "it", "its", "they", "their", "them",
    "row", "rows", "line", "lines", "record", "records", "entry", "entries",
    "contain", "contains", "containing", "include", "includes", "including",
    "mention", "mentions", "word", "value", "values", "number", "times", "all",
    "any", "some", "each", "per", "both", "table", "file", "document", "data",
}  # fmt: skip

# At most this many words are counted per column, so the statistics stay short.
MAX_COUNTED_WORDS = 5

# Numeric columns that are labels, not quantities: adding years or IDs makes no sense.
# Whole words only, so "Paid", "Valid" or "Width" are not mistaken for "id".
LABEL_WORDS = {"year", "date", "id", "code", "number", "no", "zip", "phone"}

# Group totals are only computed for text columns with at most this many values
# (e.g. a few regions), so the statistics stay short enough for the prompt.
MAX_GROUPS = 20


def needs_table_tool(question: str, tables: dict[str, pd.DataFrame]) -> bool:
    """Decide whether the question calls for the table statistics tool.

    True if tables were uploaded and the question uses a calculation word
    (e.g. "highest", "total"), names a column of a table (e.g. "Sales"), or asks
    "how many" about a word found in a table (e.g. "How many baskets contain tea?").
    """
    if not tables:
        return False
    words = set(re.findall(r"[a-z]+", question.lower()))
    if words & CALCULATION_WORDS:
        return True
    columns = {str(column).lower() for table in tables.values() for column in table.columns}
    if any(column in question.lower() for column in columns):
        return True
    return bool(COUNT_QUESTION.search(question)) and any(
        count_rows_containing(question, table) for table in tables.values()
    )


def is_label_column(name: str) -> bool:
    """Whether a column name is a label (a year, an ID...) rather than a quantity.

    The name is split into words, also in "Customer_ID", "order-no" or "OrderID".
    "Number of employees" is a quantity: "number" and "no" only mark a label when
    they are not followed by "of".
    """
    # Split "OrderID" and "orderId" into "Order ID" and "order Id", then into words.
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name)
    words = re.findall(r"[a-z]+", spaced.lower())
    for position, word in enumerate(words):
        followed_by_of = words[position + 1 : position + 2] == ["of"]
        if word in LABEL_WORDS and not (word in {"number", "no"} and followed_by_of):
            return True
    return False


def count_rows_containing(question: str, table: pd.DataFrame) -> list[str]:
    """Count the rows whose text contains a word of the question.

    Answers questions such as "How many transactions contain tea?", which the search
    alone cannot: it only reads a few rows. Words are matched whole and without case,
    so "tea" does not count "steak". Common words and column names are skipped.

    When several words are found, the rows containing all of them are counted too
    ("How many baskets have both tea and coffee?").

    Example: ['Rows where Transaction contains "tea": 32 of 250.']
    """
    columns = {str(column).lower() for column in table.columns}
    candidates = [
        word
        for word in dict.fromkeys(re.findall(r"[a-z][a-z'-]*[a-z]|[a-z]", question.lower()))
        if word not in COUNT_IGNORED_WORDS
        and word not in CALCULATION_WORDS
        and word not in columns
        and len(word) > 1
    ]
    lines = []
    for column in table.columns:
        if pd.api.types.is_numeric_dtype(table[column]):
            continue
        texts = table[column].dropna().astype(str)
        found: dict[str, pd.Series] = {}
        for word in candidates:
            pattern = rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])"
            contains = texts.str.contains(pattern, case=False, regex=True)
            if contains.any():
                found[word] = contains
                lines.append(
                    f'Rows where {column} contains "{word}": {int(contains.sum())} of {len(table)}.'
                )
            if len(found) == MAX_COUNTED_WORDS:
                break
        if len(found) > 1:
            together = pd.concat(found.values(), axis=1).all(axis=1)
            words = ", ".join(f'"{word}"' for word in found)
            lines.append(
                f"Rows where {column} contains all of {words}: "
                f"{int(together.sum())} of {len(table)}."
            )
    return lines


def table_statistics(name: str, table: pd.DataFrame, question: str = "") -> str:
    """Describe a table with exact statistics, as text for the LLM.

    With the question, the rows containing each of its words are also counted
    (see count_rows_containing()).

    Example:
        Table sales.csv: 3 rows. Columns: Region, Year, Sales.
        Sales: total 2850, average 950, highest 1200 (Region: West, Year: 2024),
        lowest 700 (Region: North, Year: 2024).
        Total Sales by Region: West 1200, East 950, North 700.
    """
    numeric = [
        c
        for c in table.columns
        if pd.api.types.is_numeric_dtype(table[c]) and not is_label_column(str(c))
    ]
    text = [c for c in table.columns if not pd.api.types.is_numeric_dtype(table[c])]
    lines = [f"Table {name}: {len(table)} rows. Columns: {', '.join(map(str, table.columns))}."]

    for column in numeric:
        values = table[column].dropna()
        if values.empty:
            continue
        top, bottom = values.idxmax(), values.idxmin()
        lines.append(
            f"{column}: total {_number(values.sum())}, average {_number(values.mean())}, "
            f"highest {_number(values[top])} ({_describe_row(table, top, column)}), "
            f"lowest {_number(values[bottom])} ({_describe_row(table, bottom, column)})."
        )

    # Totals per group, e.g. sales per region, when a group has several rows.
    for group in text:
        groups = table[group].dropna()
        if not 1 < groups.nunique() <= MAX_GROUPS or groups.nunique() == len(groups):
            continue
        for column in numeric:
            totals = table.groupby(group)[column].sum().sort_values(ascending=False)
            items = ", ".join(f"{key} {_number(value)}" for key, value in totals.items())
            lines.append(f"Total {column} by {group}: {items}.")

    if question:
        lines.extend(count_rows_containing(question, table))
    return "\n".join(lines)


def _describe_row(table: pd.DataFrame, index: object, skip: str) -> str:
    """Name a row by its other values, e.g. "Region: West, Year: 2024"."""
    row = table.loc[index]
    cells = [
        f"{column}: {_number(row[column]) if isinstance(row[column], int | float) else row[column]}"
        for column in table.columns
        if column != skip and not pd.isna(row[column])
    ]
    return ", ".join(cells[:4])


def _number(value: float) -> str:
    """Show whole numbers without decimals and others with at most 2 decimals."""
    return str(int(value)) if float(value).is_integer() else f"{float(value):.2f}"
