"""Command-line entry point for the Face Recognition System."""
from __future__ import annotations

import argparse
import sys

from app import enroll, recognize
from models import ModelFilesMissingError
from storage import IdentityStore, StoreError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local webcam face enrollment and recognition.")
    commands = parser.add_subparsers(dest="command", required=True)
    enroll_parser = commands.add_parser("enroll", help="Enroll one person using webcam captures.")
    enroll_parser.add_argument("--name", help="Display name to enroll. Prompts when omitted.")
    enroll_parser.add_argument("--replace", action="store_true", help="Replace an existing name.")
    enroll_parser.add_argument(
        "--allow-similar-face",
        action="store_true",
        help="Allow enrollment even when it closely matches an existing identity.",
    )
    commands.add_parser("recognize", help="Recognize faces from the webcam.")
    commands.add_parser("list", help="List locally enrolled identities.")
    delete_parser = commands.add_parser("delete", help="Delete one locally enrolled identity.")
    delete_parser.add_argument("name", help="Name of the identity to delete.")
    delete_parser.add_argument("--yes", action="store_true", help="Delete without a confirmation prompt.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.command == "enroll":
            name = args.name or input("Name to enroll: ").strip()
            if not name:
                raise RuntimeError("Name cannot be empty.")
            enroll(name, replace=args.replace, allow_similar_face=args.allow_similar_face)
        elif args.command == "recognize":
            recognize()
        elif args.command == "list":
            identities = IdentityStore().load()
            if not identities:
                print("No identities are enrolled.")
            for identity in identities:
                print(f"{identity.name} | {identity.sample_count} samples | {identity.created_at}")
        elif args.command == "delete":
            if not args.yes:
                confirmation = input(f"Delete '{args.name}' permanently? [y/N]: ").strip().casefold()
                if confirmation not in {"y", "yes"}:
                    print("Deletion cancelled.")
                    return 0
            deleted = IdentityStore().delete(args.name)
            print(f"Deleted '{deleted.name}'.")
        return 0
    except (ModelFilesMissingError, StoreError, RuntimeError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
