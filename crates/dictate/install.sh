#!/bin/sh
# Build and install memo-dictate as a systemd user service.
#   MEMO_URL=https://memo.example.com crates/dictate/install.sh
set -eu
cd "$(dirname "$0")"
cargo install --quiet --locked --path .
mkdir -p ~/.config/systemd/user ~/.config/memo
install -m 644 memo-dictate.service ~/.config/systemd/user/memo-dictate.service
if [ ! -f ~/.config/memo/dictate.env ]; then
  echo "MEMO_URL=${MEMO_URL:-http://localhost:8000}" > ~/.config/memo/dictate.env
fi
systemctl --user daemon-reload
systemctl --user enable --quiet memo-dictate
systemctl --user restart memo-dictate
echo "memo-dictate running; logs: journalctl --user -u memo-dictate -f"
