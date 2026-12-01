#!/bin/sh
# Install memo-dictate as a systemd user service.
#
# From a release archive (uses the bundled binary) or a source checkout (builds it):
#   MEMO_URL=http://your-memo-host:8000 ./install.sh
set -eu
cd "$(dirname "$0")"
mkdir -p ~/.local/bin ~/.config/systemd/user ~/.config/memo
if [ -x ./memo-dictate ]; then
  install -m 755 memo-dictate ~/.local/bin/memo-dictate
else
  RUSTFLAGS="" cargo install --quiet --locked --path . --root ~/.local
fi
install -m 644 memo-dictate.service ~/.config/systemd/user/memo-dictate.service
if [ ! -f ~/.config/memo/dictate.env ]; then
  echo "MEMO_URL=${MEMO_URL:-http://localhost:8000}" > ~/.config/memo/dictate.env
fi
systemctl --user daemon-reload
systemctl --user enable --quiet memo-dictate
systemctl --user restart memo-dictate
echo "memo-dictate running; logs: journalctl --user -u memo-dictate -f"
