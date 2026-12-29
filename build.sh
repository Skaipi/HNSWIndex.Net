#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
dotnet msbuild bindings/native/HNSWIndexNative.csproj -restore -t:SharpBindPackage -p:Configuration=Release "$@"
