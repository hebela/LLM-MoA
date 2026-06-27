import argparse
import sys
from dotenv import load_dotenv
from moa import run

load_dotenv()


def main() -> None:
    parser = argparse.ArgumentParser(description="Mixture-of-Agents CLI")
    parser.add_argument("--prompt", "-p", type=str, help="The question to ask all models")
    args = parser.parse_args()

    if args.prompt:
        prompt = args.prompt
    elif not sys.stdin.isatty():
        prompt = sys.stdin.read().strip()
    else:
        prompt = input("Enter your prompt: ").strip()

    if not prompt:
        print("Error: no prompt provided.", file=sys.stderr)
        sys.exit(1)

    print("Querying 4 proposer models in parallel...\n")

    proposals, synthesis = run(prompt)

    print("=" * 60)
    print("PROPOSER RESPONSES")
    print("=" * 60)
    for p in proposals:
        model_short = p["model"].split("/")[-1]
        print(f"\n[{model_short}]")
        if p["error"]:
            print(f"  ERROR: {p['error']}")
        else:
            print(p["response"])

    print("\n" + "=" * 60)
    print("AGGREGATED SYNTHESIS  (Claude Sonnet)")
    print("=" * 60 + "\n")
    print(synthesis)


if __name__ == "__main__":
    main()
