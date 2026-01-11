uv run python -m nuitka \
  --standalone \
  --macos-create-app-bundle \
  --include-package-data=flet \
  --output-dir=build \
  "--output-filename=Verb Construction Frequency List Creator" \
  ./src/app.py