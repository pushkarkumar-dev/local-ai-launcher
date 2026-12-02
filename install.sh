#!/usr/bin/env zsh
# Install claude-local, codex-local and local-ai-launcher into ~/bin as
# symlinks to this project, and make sure ~/bin is on PATH (once).
#
#   ./install.sh              install
#   ./install.sh --uninstall  remove the symlinks (only ones pointing here)
#
# Never touches ~/.claude or ~/.codex. ~/.zshrc is backed up before the one
# PATH line is appended, and only if no line for ~/bin exists yet.

set -euo pipefail

PROJECT="${0:A:h}"
BIN_DIR="$HOME/bin"
ZSHRC="$HOME/.zshrc"
COMMANDS=(claude-local codex-local local-ai-launcher)
MARKER="# Added by local-ai-launcher install.sh"

say()  { print -P "%F{green}✔%f $*"; }
note() { print -P "%F{yellow}!%f $*"; }

if [[ "${1:-}" == "--uninstall" ]]; then
  for cmd in $COMMANDS; do
    target="$BIN_DIR/$cmd"
    if [[ -L "$target" && "${target:A}" == "$PROJECT/bin/$cmd" ]]; then
      rm "$target" && say "removed $target"
    elif [[ -e "$target" ]]; then
      note "left $target alone (it does not point to this project)"
    fi
  done
  note "The PATH line in ~/.zshrc (if any) was left in place."
  exit 0
fi

# 1. Python check
if ! command -v python3 >/dev/null 2>&1; then
  print -u2 "python3 is required"; exit 1
fi
python3 - <<'EOF' || { print -u2 "Python 3.9 or newer is required"; exit 1; }
import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)
EOF

# 2. Executable bits
chmod +x "$PROJECT"/bin/*

# 3. Symlinks
mkdir -p "$BIN_DIR"
for cmd in $COMMANDS; do
  target="$BIN_DIR/$cmd"
  if [[ -L "$target" ]]; then
    if [[ "${target:A}" == "$PROJECT/bin/$cmd" ]]; then
      say "$target already points here"
      continue
    fi
    note "$target is a symlink to ${target:A}; replacing it"
    rm "$target"
  elif [[ -e "$target" ]]; then
    print -u2 "Refusing to overwrite $target (not a symlink). Move it away and re-run."
    exit 1
  fi
  ln -s "$PROJECT/bin/$cmd" "$target"
  say "linked $target → $PROJECT/bin/$cmd"
done

# 4. Personal config
if [[ ! -f "$PROJECT/config/config.json" ]]; then
  cp "$PROJECT/config/config.example.json" "$PROJECT/config/config.json"
  say "created config/config.json from config.example.json"
else
  say "config/config.json already exists (kept)"
fi

# 5. PATH (only if ~/.zshrc has no line adding ~/bin yet)
if [[ -f "$ZSHRC" ]] && grep -Eq '(\$HOME|~|\$\{HOME\}|'"$HOME"')/bin([":]|$)' "$ZSHRC" \
     && grep -Eq 'PATH=.*(\$HOME|~|\$\{HOME\}|'"$HOME"')/bin([":]|$)' "$ZSHRC"; then
  say "~/.zshrc already adds ~/bin to PATH"
else
  backup="$ZSHRC.local-ai-launcher.bak.$(date +%Y%m%d%H%M%S)"
  [[ -f "$ZSHRC" ]] && cp -p "$ZSHRC" "$backup" && say "backed up ~/.zshrc to $backup"
  {
    print ""
    print "$MARKER"
    print '[[ ":$PATH:" == *":$HOME/bin:"* ]] || export PATH="$PATH:$HOME/bin"'
  } >> "$ZSHRC"
  say "added ~/bin to PATH in ~/.zshrc (open a new terminal or run: source ~/.zshrc)"
fi

print ""
say "Installed. Try:  local-ai-launcher doctor"
