#!/usr/bin/env sh
# kestrel installer — Linux & macOS.
# Usage:  curl --proto '=https' --tlsv1.2 -fsSL \
#           https://raw.githubusercontent.com/daemonizer/kestrel/main/install.sh | sh
# Env:    KESTREL_VERSION=v0.1.0   pin a release (default: latest)
#         KESTREL_INSTALL_DIR=...  install prefix bin dir (default: ~/.local/bin)
set -eu

REPO="daemonizer/kestrel"
BIN_NAME="kestrel"

say()  { printf '%s\n' "$*"; }
fail() { printf 'kestrel installer: %s\n' "$*" >&2; exit 1; }

# ── detect platform ─────────────────────────────────────────────────────────
OS="$(uname -s)"
ARCH="$(uname -m)"
case "$OS" in
    Linux) PLATFORM_OS="unknown-linux-musl" ;;
    Darwin) PLATFORM_OS="apple-darwin" ;;
    *) fail "unsupported OS '$OS' (linux/macOS only — Windows: use install.ps1)" ;;
esac
case "$ARCH" in
    x86_64|amd64) PLATFORM_ARCH="x86_64" ;;
    aarch64|arm64) PLATFORM_ARCH="aarch64" ;;
    *) fail "unsupported architecture '$ARCH'" ;;
esac
TARGET="${PLATFORM_ARCH}-${PLATFORM_OS}"

# ── resolve version ─────────────────────────────────────────────────────────
VERSION="${KESTREL_VERSION:-}"
if [ -z "$VERSION" ]; then
    say "→ resolving latest release…"
    VERSION="$(curl --proto '=https' --tlsv1.2 -fsSL \
        "https://api.github.com/repos/${REPO}/releases/latest" \
        | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -n1)"
    [ -n "$VERSION" ] || fail "could not resolve the latest release (offline? private repo?)"
fi
say "→ kestrel ${VERSION} for ${TARGET}"

ASSET="kestrel-${VERSION#v}-${TARGET}.tar.gz"
BASE="https://github.com/${REPO}/releases/download/${VERSION}"
URL="${BASE}/${ASSET}"

# ── download + verify ───────────────────────────────────────────────────────
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
say "→ downloading ${URL}"
curl --proto '=https' --tlsv1.2 -fSL --retry 3 -o "${TMP}/${ASSET}" "$URL" \
    || fail "download failed — check that ${ASSET} exists on ${BASE}"

curl --proto '=https' --tlsv1.2 -fsSL -o "${TMP}/${ASSET}.sha256" "${URL}.sha256" \
    || say "   (checksum sidecar unavailable — skipping verification)"
if [ -f "${TMP}/${ASSET}.sha256" ]; then
    EXPECTED="$(cut -d' ' -f1 "${TMP}/${ASSET}.sha256")"
    if command -v sha256sum >/dev/null 2>&1; then
        ACTUAL="$(sha256sum "${TMP}/${ASSET}" | cut -d' ' -f1)"
    else
        ACTUAL="$(shasum -a 256 "${TMP}/${ASSET}" | cut -d' ' -f1)"
    fi
    [ "$ACTUAL" = "$EXPECTED" ] || fail "checksum mismatch (${ACTUAL} != ${EXPECTED})"
    say "✓ checksum verified"
fi

# ── extract + install ───────────────────────────────────────────────────────
tar xzf "${TMP}/${ASSET}" -C "$TMP"
BIN_SRC="${TMP}/kestrel-${VERSION#v}-${TARGET}/${BIN_NAME}"
[ -f "$BIN_SRC" ] || fail "archive layout unexpected — ${BIN_NAME} not found"

INSTALL_DIR="${KESTREL_INSTALL_DIR:-$HOME/.local/bin}"
mkdir -p "$INSTALL_DIR"
mv "$BIN_SRC" "${INSTALL_DIR}/${BIN_NAME}"
chmod +x "${INSTALL_DIR}/${BIN_NAME}"

# ── PATH guidance ───────────────────────────────────────────────────────────
case ":$PATH:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
        say ""
        say "NOTE: ${INSTALL_DIR} is not on your PATH."
        say "      add:  export PATH=\"${INSTALL_DIR}:\$PATH\"   (to your shell rc)"
        ;;
esac

say "✓ installed ${INSTALL_DIR}/${BIN_NAME}  ($( "${INSTALL_DIR}/${BIN_NAME}" --version 2>/dev/null || echo 'kestrel' ))"
say "  next: run 'kestrel top' — or 'kestrel --help'"
