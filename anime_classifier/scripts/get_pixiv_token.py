import argparse
import asyncio
import inspect
import pathlib
from typing import Any

from gppt import GetPixivToken


def extract_refresh_token(result: Any) -> str:
    if isinstance(result, dict):
        token = result.get("refresh_token")
        if token:
            return str(token)
        response = result.get("response")
        if isinstance(response, dict):
            token = response.get("refresh_token")
            if token:
                return str(token)

    response = getattr(result, "response", None)
    if isinstance(response, dict):
        token = response.get("refresh_token")
        if token:
            return str(token)

    # Some client versions return a response-like object with nested .response dict.
    nested = getattr(response, "response", None)
    if isinstance(nested, dict):
        token = nested.get("refresh_token")
        if token:
            return str(token)

    # Last attempt: read refresh_token as direct attribute.
    token_attr = getattr(result, "refresh_token", None)
    if token_attr:
        return str(token_attr)

    raise RuntimeError("Could not parse refresh_token from gppt response")


def resolve_login_result(value: Any) -> Any:
    if inspect.isawaitable(value):
        try:
            return asyncio.run(value)
        except RuntimeError:
            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(value)
            finally:
                loop.close()
    return value


def write_env_token(project_root: pathlib.Path, token: str) -> pathlib.Path:
    env_path = project_root / ".env"

    lines = []
    if env_path.exists():
        lines = env_path.read_text(encoding="utf-8").splitlines()

    key = "PIXIV_REFRESH_TOKEN="
    updated = False
    for i, line in enumerate(lines):
        if line.startswith(key):
            lines[i] = f"{key}{token}"
            updated = True
            break

    if not updated:
        lines.append(f"{key}{token}")

    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return env_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Get Pixiv refresh token using gppt and save to .env")
    parser.add_argument(
        "--mode",
        choices=["interactive", "headless"],
        default="interactive",
        help="interactive: browser login; headless: username/password login",
    )
    parser.add_argument("--username", type=str, default=None, help="Pixiv username/email (headless mode)")
    parser.add_argument("--password", type=str, default=None, help="Pixiv password (headless mode)")
    parser.add_argument("--print-token", action="store_true", help="Print full refresh token to stdout")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.mode == "headless" and (not args.username or not args.password):
        raise ValueError("Headless mode requires --username and --password")

    if args.mode == "headless":
        client = GetPixivToken(headless=True)
        result = resolve_login_result(client.login(username=args.username, password=args.password))
    else:
        client = GetPixivToken(headless=False)
        result = resolve_login_result(client.login())

    refresh_token = extract_refresh_token(result)

    project_root = pathlib.Path(__file__).resolve().parents[1]
    env_path = write_env_token(project_root, refresh_token)

    if args.print_token:
        print(f"refresh_token={refresh_token}")
    else:
        masked = refresh_token[:6] + "..." + refresh_token[-4:]
        print(f"[OK] PIXIV_REFRESH_TOKEN saved to {env_path} ({masked})")


if __name__ == "__main__":
    main()
