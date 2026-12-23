"""Command-line entry point for the Traffic Analysis package."""

from argparse import ArgumentParser


def main() -> None:
    parser = ArgumentParser(prog="traffic", description="Traffic Analysis pipeline")
    parser.parse_args()
    parser.print_help()
