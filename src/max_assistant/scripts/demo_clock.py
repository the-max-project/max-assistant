# Copyright (c) 2026, Robert Begg
# Licensed under the MIT License. See LICENSE for more details.
"""
CLI helper for controlling the simulated clock and injecting demo events against
a running max-assistant instance started with `ENABLE_DEMO_CONTROLS=true`.

Examples:
    python -m max_assistant.scripts.demo_clock status
    python -m max_assistant.scripts.demo_clock set "{epoch+7d} 08:00:00"
    python -m max_assistant.scripts.demo_clock advance --minutes 15
    python -m max_assistant.scripts.demo_clock advance --to "09:30:00"
    python -m max_assistant.scripts.demo_clock scale 60
    python -m max_assistant.scripts.demo_clock reset
    python -m max_assistant.scripts.demo_clock event state.sleep --payload '{"state":"awake","username":"Margaret.Miller"}'
"""
import argparse
import json
import os
import sys
from typing import Any, Optional
from urllib import error, request


def _request_json(base_url: str, path: str, method: str = "GET", body: Optional[dict[str, Any]] = None) -> dict:
    url = f"{base_url.rstrip('/')}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = request.Request(url, data=data, headers=headers, method=method)
    try:
        with request.urlopen(req, timeout=10.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        hint = " (Is ENABLE_DEMO_CONTROLS=true set on max-assistant?)" if exc.code == 404 else ""
        print(f"HTTP {exc.code} from {url}{hint}: {detail}", file=sys.stderr)
        sys.exit(1)
    except error.URLError as exc:
        print(f"Failed to reach {url}: {exc.reason}", file=sys.stderr)
        sys.exit(1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Control max-assistant simulated demo clock and events.")
    parser.add_argument(
        "--url",
        default=os.getenv("MAX_ASSISTANT_URL", "http://localhost:9000"),
        help="Base URL of max-assistant (default: $MAX_ASSISTANT_URL or http://localhost:9000).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="Show current clock state and dataset epoch.")

    p_set = sub.add_parser("set", help="Jump simulated clock to a timestamp or {epoch+Nd} expression.")
    p_set.add_argument("to", help="Target time, e.g. '{epoch+7d} 08:00:00' or '2026-12-28 08:00:00'.")
    p_set.add_argument("--scale", type=float, default=None, help="Optional playback speed (0=paused, 1=real-time).")

    p_adv = sub.add_parser("advance", help="Advance simulated clock by a delta or to a target time.")
    p_adv.add_argument("--days", type=float, default=0.0)
    p_adv.add_argument("--hours", type=float, default=0.0)
    p_adv.add_argument("--minutes", type=float, default=0.0)
    p_adv.add_argument("--seconds", type=float, default=0.0)
    p_adv.add_argument("--to", default=None, help="Target time, e.g. '09:30:00' or '{epoch+7d} 13:15:00'.")

    p_scale = sub.add_parser("scale", help="Change simulated clock speed (0=pause, 1=normal, 60=1 min/sec).")
    p_scale.add_argument("scale", type=float)

    sub.add_parser("reset", help="Reset to real system time.")

    p_evt = sub.add_parser("event", help="Inject an event onto the assistant LocalEventBus.")
    p_evt.add_argument("topic", help="Event topic, e.g. 'state.sleep' or 'user.engagement.idle'.")
    p_evt.add_argument(
        "--payload",
        default="{}",
        help='JSON object payload, e.g. \'{"state":"awake","username":"Margaret.Miller"}\'.',
    )

    return parser


def main(argv: Optional[list[str]] = None) -> None:
    args = build_parser().parse_args(argv)

    if args.command == "status":
        res = _request_json(args.url, "/dev/clock", method="GET")
    elif args.command == "set":
        body: dict[str, Any] = {"to": args.to}
        if args.scale is not None:
            body["scale"] = args.scale
        res = _request_json(args.url, "/dev/clock/set", method="POST", body=body)
    elif args.command == "advance":
        body = {
            "days": args.days,
            "hours": args.hours,
            "minutes": args.minutes,
            "seconds": args.seconds,
            "to": args.to,
        }
        res = _request_json(args.url, "/dev/clock/advance", method="POST", body=body)
    elif args.command == "scale":
        res = _request_json(args.url, "/dev/clock/scale", method="POST", body={"scale": args.scale})
    elif args.command == "reset":
        res = _request_json(args.url, "/dev/clock/reset", method="POST", body={})
    elif args.command == "event":
        try:
            payload = json.loads(args.payload)
        except json.JSONDecodeError as exc:
            print(f"Invalid JSON for --payload: {exc}", file=sys.stderr)
            sys.exit(2)
        res = _request_json(
            args.url,
            "/dev/events",
            method="POST",
            body={"topic": args.topic, "payload": payload},
        )
    else:
        sys.exit(2)

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
