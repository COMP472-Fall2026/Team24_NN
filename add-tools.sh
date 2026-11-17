#!/bin/bash
set -xeuo pipefail

echo $(whoami)

git config --global alias.s "status -s"
fmt=""
# fmt+=" %C(red)%h"                   # short hash
fmt+=" %C(bold blue)<%an>"           # author
fmt+=" %C(cyan)%cd"                  # date
fmt+=" %C(green)(%cr)"              # relative time
fmt+=" %C(reset)"                   # reset
fmt+=" %s"                          # message
fmt+=" %C(yellow)%d"               # refs
git config --global alias.l "log --color --graph --pretty=format:'$fmt' --abbrev-commit --date=format:'%Y-%m-%d %H:%M:%S'"
git config --global alias.p "pull"
git config --global alias.ds "diff --stat HEAD"
git config --global alias.coma "commit -am"
git config --global merge.noEdit true
git config --global pull.rebase false

git config --list --global

echo "complete -E -f" >> ~/.bashrc
echo "bind 'TAB: menu-complete'" >> ~/.bashrc

al="alias l='ls -1XA'"
grep --quiet --line-regexp --fixed-strings "$al" ~/.bashrc ||
printf '\n%s\n' "$al" >> ~/.bashrc
hash -r




curl -LsSf https://astral.sh/uv/install.sh | sh
curl https://install.duckdb.org | DUCKDB_VERSION=2.0.0 bash

cmd="export PATH='/home/$(whoami)/.duckdb/cli/2.0.0':\$PATH"
grep --quiet --line-regexp --fixed-strings "$cmd" ~/.bashrc ||
printf '\n%s\n' "$cmd" >> ~/.bashrc
hash -r


export PATH="/home/$(whoami)/.duckdb/cli/2.0.0:$PATH"
duckdb --version

code --install-extension analytic-signal.preview-pdf 2>/dev/null || true

sudo rm -f /etc/apt/sources.list.d/yarn.list

sudo apt-get update -qq 2>/dev/null || true
sudo apt-get install -qq -y libarchive-tools
sudo apt-get install -qq -y poppler-utils

# LLVM
sudo apt-get install -qq -y llvm             # llvm-objdump, llvm-nm, llvm-readelf, llvm-ar, llvm-symbolizer
sudo apt-get install -qq -y clang-format     # formatter
sudo apt-get install -qq -y clang-tidy       # linter / static analyzer
sudo apt-get install -qq -y clang-tools    # scan-build (Clang Static Analyzer)
sudo apt-get install -qq -y clang          # C/C++ compiler
sudo apt-get install -qq -y lld            # LLVM linker
sudo apt-get install -qq -y clangd         # language server (IDE completion, go-to-definition)
sudo apt-get install -qq -y lldb           # debugger

# sudo apt-get install -qq -y pandoc
# sudo apt-get install -qq -y texlive
# sudo apt-get install -qq -y texlive-xetex texlive-fonts-recommended texlive-plain-generic
# sudo apt-get install -qq -y texlive-fonts-extra

# sudo $(which uv) run playwright install-deps chromium
# sudo $(which uv) run playwright install chromium

exec bash
