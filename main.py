"""
main.py — GeoFaciesRAG Entry Point
====================================
Gives Claude Code and new users a clear starting point.
Run this first to verify the environment before touching anything else.
"""

import sys
import os


def check_environment():
    print("Checking environment...")

    # Python version
    if sys.version_info < (3, 10):
        print(f"  ✗ Python {sys.version} — need 3.10+")
        sys.exit(1)
    print(f"  ✓ Python {sys.version_info.major}.{sys.version_info.minor}")

    # .env file
    if not os.path.exists(".env"):
        print("  ✗ .env file missing — copy .env.example to .env and add your key")
        sys.exit(1)
    print("  ✓ .env found")

    # Packages — must run before any third-party imports below
    print("\nChecking packages...")
    packages = [
        ("dotenv",              "python-dotenv"),
        ("langchain",           "langchain"),
        ("langchain_openai",    "langchain-openai"),
        ("langchain_community", "langchain-community"),
        ("chromadb",            "chromadb"),
        ("streamlit",           "streamlit"),
        ("pypdf",               "pypdf"),
    ]
    all_ok = True
    for module, pkg in packages:
        try:
            __import__(module)
            print(f"  ✓ {pkg}")
        except ImportError:
            print(f"  ✗ {pkg} not installed — run: pip install -r requirements.txt")
            all_ok = False

    if not all_ok:
        sys.exit(1)

    # API key
    from dotenv import load_dotenv
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        print("\n  ✗ OPENAI_API_KEY not set in .env")
        sys.exit(1)
    print("  ✓ OPENAI_API_KEY loaded")

    # pdfs folder
    from pathlib import Path
    pdf_folder = Path("pdfs")
    if not pdf_folder.exists():
        pdf_folder.mkdir(parents=True)
        (pdf_folder / "textbooks").mkdir()
        (pdf_folder / "papers").mkdir()
        (pdf_folder / "well_reports").mkdir()
        (pdf_folder / "interp_reports").mkdir()
        print("  ✓ pdfs/ folder created")
    else:
        pdfs = list(pdf_folder.glob("**/*.pdf"))
        print(f"  ✓ pdfs/ folder exists — {len(pdfs)} PDF(s) found")

    print("\n✓ Environment OK")
    print("\nNext steps:")
    print("  1. Add PDFs to pdfs/ subfolders")
    print("  2. python indexer.py       ← build knowledge base")
    print("  3. streamlit run app.py    ← launch chatbot")


if __name__ == "__main__":
    check_environment()