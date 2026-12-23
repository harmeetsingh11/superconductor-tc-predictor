"""Call a running prediction service and print the results.

Start the service first (make serve, or the Docker container), then:
    uv run python scripts/request_example.py
    uv run python scripts/request_example.py --url http://localhost:9696 YBa2Cu3O7 MgB2

Uses only the Python standard library, so it works anywhere Python does.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request

DEFAULT_FORMULAS = ["HgBa2Ca2Cu3O8", "YBa2Cu3O7", "MgB2", "Ba0.6K0.4Fe2As2", "Nb3Sn", "Al"]


def post(url: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("formulas", nargs="*", default=DEFAULT_FORMULAS)
    parser.add_argument("--url", default="http://localhost:9696")
    args = parser.parse_args()

    try:
        single = post(f"{args.url}/predict", {"formula": args.formulas[0]})
        screen = post(f"{args.url}/screen", {"formulas": args.formulas})
    except urllib.error.URLError as error:
        print(f"Could not reach {args.url}: {error}. Is the service running?", file=sys.stderr)
        return 1

    print(f"POST /predict  {single['formula']}")
    print(json.dumps(single, indent=2))
    print(f"\nPOST /screen  {len(args.formulas)} formulas, ranked by predicted Tc")
    print(f"{'rank':>4}  {'formula':<18} {'Tc (K)':>7}  {'80% interval (K)':>17}  P(>=77 K)")
    for r in screen["results"]:
        interval = f"{r['interval']['low_k']:.1f} - {r['interval']['high_k']:.1f}"
        print(
            f"{r['rank']:>4}  {r['formula']:<18} {r['tc_k']:>7.1f}  {interval:>17}"
            f"  {r['above_77k']['probability']:>9.2f}"
        )
    for e in screen["errors"]:
        print(f"   -  {e['formula']:<18} error: {e['error']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
