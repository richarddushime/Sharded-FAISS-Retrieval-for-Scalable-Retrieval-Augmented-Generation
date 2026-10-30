#!/usr/bin/env bash
set -euo pipefail

# WAN emulation helper for Linux using tc/netem.
#
# netem delays only packets leaving <iface>, so <delay> is applied once per crossing:
# the round-trip time grows by <delay> if one direction crosses the interface and by
# twice <delay> if both do (as on loopback).
#
# Example:
#   sudo ./scripts/wan_emulation.sh apply eth0 50ms 1%
#   sudo ./scripts/wan_emulation.sh clear eth0

usage() {
  echo "Usage:"
  echo "  $0 apply <iface> <delay> [loss]"
  echo "  $0 clear <iface>"
  echo ""
  echo "Examples:"
  echo "  sudo $0 apply eth0 50ms 0.5%"
  echo "  sudo $0 clear eth0"
}

cmd="${1:-}"
iface="${2:-}"

if [[ -z "${cmd}" || -z "${iface}" ]]; then
  usage
  exit 2
fi

if [[ "${cmd}" == "apply" ]]; then
  delay="${3:-}"
  loss="${4:-0%}"
  if [[ -z "${delay}" ]]; then
    usage
    exit 2
  fi
  echo "Applying netem on ${iface}: delay=${delay} loss=${loss}"
  tc qdisc replace dev "${iface}" root netem delay "${delay}" loss "${loss}"
elif [[ "${cmd}" == "clear" ]]; then
  echo "Clearing netem on ${iface}"
  tc qdisc del dev "${iface}" root || true
else
  usage
  exit 2
fi

