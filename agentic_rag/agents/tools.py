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

# Group totals are only computed for columns with at most this many values
# (e.g. a few regions or years), so the statistics stay short enough for the prompt.
MAX_GROUPS = 20

# Words asking for an average rather than a total, in group statistics.
AVERAGE_WORDS = {"average", "avg", "mean"}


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

    Without a question, every statistic is given. With a question, they focus on it,
    so the small LLM has fewer numbers to choose from (it once copied the total of
    the wrong region from a long list):
    - only the columns the question names, when it names some ("total sales"),
      and totals per group only for the groups it names ("by region");
    - rows matching the values it names are added up ("West in 2023"), or given
      in full when only one row matches ("the Paris office");
    - groups use averages when it asks for one ("average sales by region");
    - the rows containing each of its words are counted (count_rows_containing()).

    Example, for "Which year had the highest total sales?":
        Table sales.csv: 4 rows. Columns: Region, Year, Sales.
        Sales: total 3850, average 962.50, highest 1200 (Region: West, Year: 2024),
        lowest 700 (Region: North, Year: 2024).
        Total Sales by Year: 2023 1950, 2024 1900.
    """
    numeric = [
        c
        for c in table.columns
        if pd.api.types.is_numeric_dtype(table[c]) and not is_label_column(str(c))
    ]
    # Columns that can group rows: text columns and labels such as a year, when
    # they have a few repeated values (not an ID, which is different on each row).
    groups = [c for c in table.columns if c not in numeric and _is_group_column(table[c])]
    lines = [f"Table {name}: {len(table)} rows. Columns: {', '.join(map(str, table.columns))}."]

    quantities = numeric
    named_numeric = [c for c in numeric if _names_column(question, str(c))]
    named_groups = [c for c in groups if _names_column(question, str(c))]
    numeric = named_numeric or numeric
    # With a question, groups only when it names one ("by region", "which year"):
    # "the average of units" once got the average of one region as its answer.
    groups = named_groups if question else groups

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

    conditions: dict = {}
    if question:
        matching, conditions = _matching_rows(question, table, quantities, numeric)
        lines.extend(matching)

    # Totals per group, e.g. sales per region or per year. Not when rows matched the
    # values the question names: "North in 2025" once got the North's total for all
    # years from this list, while the line above said that no row matches.
    average = bool(set(re.findall(r"[a-z]+", question.lower())) & AVERAGE_WORDS)
    kind = "average" if average else "total"
    for group in [] if conditions else groups:
        for column in numeric:
            grouped = table.groupby(group)[column]
            values = (grouped.mean() if average else grouped.sum()).sort_values(ascending=False)
            items = ", ".join(f"{_value(key)} {_number(value)}" for key, value in values.items())
            lines.append(f"{kind.capitalize()} {column} by {group}: {items}.")
            # Spelled out, as the questions ask it ("which region had the highest...").
            lines.append(
                f"Highest {kind} {column} by {group}: {_value(values.index[0])} "
                f"({_number(values.iloc[0])}). Lowest: {_value(values.index[-1])} "
                f"({_number(values.iloc[-1])})."
            )

    if question:
        # A value already used above ("City is Paris") is not counted again: the
        # count of rows naming Paris (1) would read as an answer to "How many...".
        used = {
            (str(column), word)
            for column, value in conditions.items()
            for word in re.findall(r"[a-z0-9]+", _value(value).lower())
        }
        for line in count_rows_containing(question, table):
            found = re.match(r'Rows where (.+) contains "([^"]+)":', line)
            if not (found and (found[1], found[2]) in used):
                lines.append(line)
    return "\n".join(lines)


def _is_group_column(values: pd.Series) -> bool:
    """Whether a column groups rows: a few values, each on several rows."""
    values = values.dropna()
    return 1 < values.nunique() <= MAX_GROUPS and values.nunique() < len(values)


def _names_column(question: str, column: str) -> bool:
    """Whether the question names a column: "paid amount" names "Paid_amount".

    Each word of the column must appear whole, also in the plural ("regions").
    """
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", column)
    words = re.findall(r"[a-z]+", spaced.lower())
    text = question.lower()
    return bool(words) and all(re.search(rf"\b{re.escape(w)}(s|es)?\b", text) for w in words)


def _matching_rows(
    question: str, table: pd.DataFrame, quantities: list, numeric: list
) -> tuple[list[str], dict]:
    """Add up the rows that match the values the question names.

    "What were the sales in 2024?" gives
    "Total Sales where Year is 2024: 3730 (4 rows)."
    A column is only used when the question names one of its values: with two
    ("2023 or 2024"), the group totals answer instead. A number that looks like the
    values of a label column but is not one of them ("in 2025" when the years are
    2023 and 2024) matches no row, so the answer is not taken from other years.

    quantities are the columns that are never matched (amounts, not labels);
    numeric are the ones added up. Returns the lines and the conditions used:
    {column: value}.
    """
    conditions: dict = {}
    for column in table.columns:
        if column in quantities:
            continue
        values = table[column].dropna().unique()
        named = [value for value in values if _mentions(question, _value(value))]
        if len(named) == 1:
            conditions[column] = named[0]
        elif not named and pd.api.types.is_numeric_dtype(table[column]):
            lengths = {len(_value(value)) for value in values}
            unknown = [n for n in re.findall(r"\b\d+\b", question) if len(n) in lengths]
            if len(unknown) == 1:
                conditions[column] = unknown[0]
    if not conditions:
        return [], conditions
    rows = table
    for column, value in conditions.items():
        rows = rows[rows[column].map(_value) == _value(value)]
    where = " and ".join(f"{column} is {_value(value)}" for column, value in conditions.items())
    if rows.empty:
        return [f"Rows where {where}: none, no row matches."], conditions
    count = f"{len(rows)} row{'s' if len(rows) > 1 else ''}"
    if len(rows) == 1:
        values = ", ".join(
            f"{column}: {_value(rows.iloc[0][column])}"
            for column in table.columns
            if column not in conditions and not pd.isna(rows.iloc[0][column])
        )
        return [f"Row where {where}: {values}."], conditions
    if not numeric:
        return [f"Rows where {where}: {count}."], conditions
    # Worded like the questions ("total sales in 2024"), so the LLM finds the line.
    return [
        f"Total {column} where {where}: {_number(rows[column].sum())} ({count})."
        for column in numeric
    ], conditions


def _mentions(question: str, value: str) -> bool:
    """Whether the question contains the value as whole words, without case."""
    if not value or value.lower() not in question.lower():
        return False
    return bool(re.search(rf"(?<![\w.]){re.escape(value)}(?![\w.])", question, re.IGNORECASE))


def _value(value: object) -> str:
    """Show a group value: 2023 rather than 2023.0."""
    return _number(value) if isinstance(value, int | float) else str(value)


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
