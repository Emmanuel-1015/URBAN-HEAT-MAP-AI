"""Ask for a password, report whether it is strong, and suggest one when it is not."""

from __future__ import annotations

import secrets
import string
import sys
from getpass import getpass

MIN_LENGTH = 12
SUGGESTED_LENGTH = 16
SYMBOLS = "!@#$%^&*()-_=+?"

COMMON_PASSWORDS = {
    "password",
    "password1",
    "123456",
    "12345678",
    "123456789",
    "qwerty",
    "abc123",
    "letmein",
    "admin",
    "welcome",
    "iloveyou",
    "monkey",
}
def problems(password: str) -> list[str]:
    """Return the rules this password fails. An empty list means it is strong."""
    found: list[str] = []
    if len(password) < MIN_LENGTH:
        found.append(f"Use at least {MIN_LENGTH} characters.")
    if not any(char.islower() for char in password):
        found.append("Add a lowercase letter.")
    if not any(char.isupper() for char in password):
        found.append("Add an uppercase letter.")
    if not any(char.isdigit() for char in password):
        found.append("Add a digit.")
    if not any(char in SYMBOLS for char in password):
        found.append("Add a symbol such as ! or ?.")
    if password.lower() in COMMON_PASSWORDS:
        found.append("This password is too common.")
    return found
def suggest_password(length: int = SUGGESTED_LENGTH) -> str:
    """Build a password that satisfies every rule in problems()."""
    groups = (
        string.ascii_lowercase,
        string.ascii_uppercase,
        string.digits,
        SYMBOLS,
    )
    chars = [secrets.choice(group) for group in groups]
    pool = "".join(groups)
    chars.extend(secrets.choice(pool) for _ in range(length - len(chars)))
    for index in range(len(chars) - 1, 0, -1):
        swap = secrets.randbelow(index + 1)
        chars[index], chars[swap] = chars[swap], chars[index]
    return "".join(chars)
def ask_yes_no(label: str) -> bool:
    while True:
        try:
            answer = input(f"{label} [Y/n]: ").strip().lower()
        except EOFError:
            print()
            return False
        if answer in {"", "y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
        print("  Enter Y or N.")
def read_password() -> str | None:
    try:
        if sys.stdin.isatty():
            return getpass("Password: ")
        return input("Password: ")
    except (EOFError, KeyboardInterrupt):
        print()
        return None
def main() -> None:
    print("Password check")
    print("Typing stays hidden. A strong password has 12 or more characters,")
    print("with uppercase, lowercase, a digit, and a symbol.")
    print()
    while True:
        password = read_password()
        if password is None:
            return
        failed = problems(password)
        if not failed:
            print("Strong.")
        else:
            print("Not strong.")
            for item in failed:
                print(f"- {item}")
            print()
            print("Try this password:")
            print(suggest_password())
        print()
        if not ask_yes_no("Check another password?"):
            return


if __name__ == "__main__":
    main()
