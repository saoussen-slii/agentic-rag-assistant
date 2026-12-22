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

# Numeric columns that are labels, not quantities: adding years or IDs makes no sense.
# Whole words only, so "Paid", "Valid" or "Width" are not mistaken for "id".
LABEL_WORDS = {"year", "date", "id", "code", "number", "no", "zip", "phone"}

# Group totals are only computed for text columns with at most this many values
# (e.g. a few regions), so the statistics stay short enough for the prompt.
MAX_GROUPS = 20


def needs_table_tool(question: str, tables: dict[str, pd.DataFrame]) -> bool:
    """Decide whether the question calls for the table statistics tool.

    True if tables were uploaded and the question uses a calculation word
    (e.g. "highest", "total") or names a column of a table (e.g. "Sales").
    """
    if not tables:
        return False
    words = set(re.findall(r"[a-z]+", question.lower()))
    if words & CALCULATION_WORDS:
        return True
    columns = {str(column).lower() for table in tables.values() for column in table.columns}
    return any(column in question.lower() for column in columns)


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


def table_statistics(name: str, table: pd.DataFrame) -> str:
    """Describe a table with exact statistics, as text for the LLM.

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
