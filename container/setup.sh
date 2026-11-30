#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

OLLAMA_IMAGE=docker.io/ollama/ollama:latest

banner() {
  cat <<'EOF'
 ___     _    _                     ___ _        _
| __|_ _(_)__| |___ _ _  __ ___ ___| __(_)_ _ __| |_
| _|\ V / / _` / -_) ' \/ _/ -_)___| _|| | '_(_-<  _|
|___|\_/|_\__,_\___|_||_\__\___|   |_| |_|_| /__/\__|
 ___    _   ___     _          _    _            _
| _ \  /_\ / __|   /_\   _____(_)__| |_ __ _ _ _| |_
|   / / _ \ (_ |  / _ \ (_-<_-< (_-<  _/ _` | ' \  _|
|_|_\/_/ \_\___| /_/ \_\/__/__/_/__/\__\__,_|_||_\__|

EOF
}

step() { printf '\n[%s/4] %s\n' "$1" "$2"; }
ok() { printf '  ✓ %s\n' "$@"; }
info() { printf '    %s\n' "$@"; }
warn() { printf '  ! %s\n' "$1"; shift; [ $# -eq 0 ] || info "$@"; }
die() { printf '  ✗ %s\n' "$1"; shift; [ $# -eq 0 ] || info "$@"; exit 1; }
ask() {
  printf '  ? %s [Y/n] ' "$1"
  read -r reply || return 1
  case $reply in [nN]*) return 1 ;; esac
}

ollama_on_host() {
  docker run --rm --add-host=host.docker.internal:host-gateway \
    -e OLLAMA_HOST=http://host.docker.internal:11434 \
    "$OLLAMA_IMAGE" list >/dev/null 2>&1
}

detect() {
  ollama_on_host && { echo native; return; }
  nvidia-smi >/dev/null 2>&1 && { echo gpu-nvidia; return; }
  [ "$desktop" = 1 ] && { echo cpu; return; }
  [ -e /dev/kfd ] && { echo gpu-amd; return; }
  [ -e /dev/dri ] && { echo gpu-vulkan; return; }
  echo cpu
}

offer_native_ollama() {
  [ -t 0 ] || return 1
  case $(uname -s) in
    Darwin)
      if [ -d /Applications/Ollama.app ] || command -v ollama >/dev/null 2>&1; then
        ask "Ollama is installed but not running. Start it now for full GPU speed?" || return 1
        open -a Ollama 2>/dev/null || nohup ollama serve >/dev/null 2>&1 &

      elif command -v brew >/dev/null 2>&1; then
        ask "Ollama is not installed. Install it with Homebrew for full GPU speed?" || return 1
        brew install ollama && brew services start ollama

      else
        info "For full GPU speed, install Ollama from https://ollama.com/download"

        return 1
      fi
      ;;
    *)
      if grep -qi microsoft /proc/version 2>/dev/null; then
        info "For GPU speed with an AMD or Intel GPU, install Ollama for Windows" \
          "(PowerShell: winget install Ollama.Ollama), start it, then run:" \
          "  sh container/setup.sh --redetect" \
          "Still not found? Set OLLAMA_HOST=0.0.0.0 in Windows and restart Ollama."

      else
        info "Docker Desktop for Linux cannot use the GPU." \
          "For GPU speed, switch to Docker Engine, then run: sh container/setup.sh --redetect"
      fi
      return 1
      ;;
  esac
  info "Waiting for Ollama to start..."

  for i in 1 2 3 4 5 6 7 8 9 10; do
    ollama_on_host && return 0
    sleep 2
  done

  warn "Ollama did not respond in time; continuing on the CPU."

  return 1
}

banner

step 1 "Docker"

docker info >/dev/null 2>&1 ||
  die "Docker is not running." "Start Docker Desktop (or Docker Engine) and run this again."

case $(docker info --format '{{.OperatingSystem}}') in
  *"Docker Desktop"*) desktop=1 ;;
  *) desktop=0 ;;
esac

ok "Docker is running"

step 2 "Documents"

ls data/raw/*.pdf >/dev/null 2>&1 ||
  die "No PDFs in data/raw/." "Download them as described in data/README.md, then run this again."
ok "$(ls data/raw/*.pdf | wc -l | tr -d ' ') PDF(s) in data/raw/"

step 3 "Ollama"

touch .env
profile=$(sed -n 's/^COMPOSE_PROFILES=//p' .env | tr -d '\r')

if [ -n "$profile" ] && [ "${1:-}" != --redetect ]; then
  info "Using profile '$profile' from .env (detect again: sh container/setup.sh --redetect)"
else
  info "Downloading the Ollama image (first run only)..."
  docker pull -q "$OLLAMA_IMAGE" >/dev/null ||
    die "Could not download $OLLAMA_IMAGE." "Check your internet connection and run this again."

  info "Detecting hardware..."
  profile=$(detect)
  if [ "$profile" = cpu ] && [ "$desktop" = 1 ] && offer_native_ollama; then
    profile=native
  fi

  grep -v -e '^COMPOSE_PROFILES=' -e '^OLLAMA_HOST=' .env > .env.tmp || true
  echo "COMPOSE_PROFILES=$profile" >> .env.tmp
  [ "$profile" != native ] || echo "OLLAMA_HOST=http://host.docker.internal:11434" >> .env.tmp
  mv .env.tmp .env
  ok "Profile '$profile' saved in .env"
fi

case $profile in
  native) ok "Ollama runs natively on this machine, with full GPU speed" ;;
  gpu-amd) ok "Ollama runs in a container on your AMD GPU (ROCm)" ;;
  gpu-vulkan) ok "Ollama runs in a container on your GPU (Vulkan)" ;;
  gpu-nvidia)
    ok "Ollama runs in a container on your NVIDIA GPU"
    [ "$desktop" = 1 ] || docker info --format '{{json .Runtimes}}' | grep -q nvidia ||
      warn "Docker has no NVIDIA runtime, so the GPU will not be found." \
        "Install the NVIDIA Container Toolkit:" \
        "https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html"
    ;;
  cpu) warn "Ollama runs in a container on the CPU, which is slow." ;;
  *)
    die "Unknown profile '$profile' in .env." \
      "Use one of: native, cpu, gpu-nvidia, gpu-amd, gpu-vulkan" \
      "or detect again: sh container/setup.sh --redetect"
    ;;
esac

step 4 "Starting the assistant"

info "The first start builds the image and downloads the model (a few minutes)." \
  "Open http://localhost:7860 when you see 'Running on local URL'." \
  "Stop with Ctrl+C. Next time, just run: docker compose up"
echo
exec docker compose up
