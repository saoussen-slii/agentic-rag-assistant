"""Personal data masking: hide emails, phone numbers and card numbers in what is shown.

Uploaded documents can contain personal data (an HR file, a customer list...).
The assistant should answer questions about their content without displaying
these details, so every answer and every passage shown is masked first.
The user's questions are masked too, before the agents, the chat history and the
logs see them.

Masking uses patterns and is tuned to avoid hiding normal numbers:
- a phone number needs 9 to 15 digits, and either a "+" or "(" prefix, digit groups
  of 2 to 4 digits ("06 12 34 56 78"), or 10 digits starting with 0 ("0612345678"),
  so years, prices, dates, decimals and order ids are kept;
- a card number must pass the Luhn checksum that every real card number passes,
  so other long numbers (order ids, IBAN-like codes...) are kept.
"""

import re

EMAIL_MASK = "[email hidden]"
PHONE_MASK = "[phone hidden]"
CARD_MASK = "[card number hidden]"

EMAIL_REGEX = re.compile(r"\b[\w.+-]+@[\w-]+(\.[\w-]+)*\.[a-z]{2,}\b", re.IGNORECASE)

# 13 to 19 digits, optionally grouped with spaces or dashes: "4111 1111 1111 1111".
CARD_REGEX = re.compile(r"(?<![\d-])\d(?:[ -]?\d){12,18}(?![\d-])")

# Digit groups separated by spaces, dots or dashes, with an optional country code
# and area code in brackets: "+33 6 12 34 56 78", "(555) 123-4567", "06.12.34.56.78".
PHONE_REGEX = re.compile(
    r"(?<![\w+])(\+\d{1,3}[ .-]?)?(\(\d{1,4}\)[ .-]?)?\d{1,4}([ .-]?\d{2,4}){2,5}(?![\w-])"
)
PHONE_MIN_DIGITS = 9
PHONE_MAX_DIGITS = 15


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def _looks_like_phone(candidate: str) -> bool:
    """Decide whether a sequence of digits found by PHONE_REGEX is a phone number."""
    digits = _digits(candidate)
    if not PHONE_MIN_DIGITS <= len(digits) <= PHONE_MAX_DIGITS:
        return False
    if candidate.startswith(("+", "(")):
        return True
    groups = re.split(r"[ .-]", candidate)
    if len(groups) == 1:
        # No separator: only a national number such as 0612345678.
        return digits.startswith("0") and len(digits) == 10
    # Separated: real phone numbers use short groups; "3.14159265" does not.
    return len(groups) >= 3 and all(1 <= len(group) <= 4 for group in groups)


def _passes_luhn(number: str) -> bool:
    """Luhn checksum: from the right, double every second digit, the sum ends in 0."""
    total = 0
    for position, digit in enumerate(int(char) for char in reversed(number)):
        if position % 2 == 1:
            digit = digit * 2 - 9 if digit > 4 else digit * 2
        total += digit
    return total % 10 == 0


def mask_pii(text: str) -> tuple[str, int]:
    """Replace emails, card numbers and phone numbers with a placeholder.

    Example:
        "Contact ana@corp.com or +33 6 12 34 56 78"
        -> "Contact [email hidden] or [phone hidden]"

    Returns:
        The masked text and the number of details hidden.
    """
    count = 0

    def mask_card(match: re.Match) -> str:
        nonlocal count
        if not _passes_luhn(_digits(match.group())):
            return match.group()
        count += 1
        return CARD_MASK

    def mask_phone(match: re.Match) -> str:
        nonlocal count
        if not _looks_like_phone(match.group()):
            return match.group()
        count += 1
        return PHONE_MASK

    text, emails = EMAIL_REGEX.subn(EMAIL_MASK, text)
    count += emails
    # Cards before phones: a card number would also look like a long phone number.
    text = CARD_REGEX.sub(mask_card, text)
    text = PHONE_REGEX.sub(mask_phone, text)
    return text, count
