#!/bin/sh
# Makes the PDFs here again from their sources (.html, .fodt) with LibreOffice.
# All content is made up. The PDFs are committed: tests do not need LibreOffice.
set -eu
cd "$(dirname "$0")"
profile=$(mktemp -d)
trap 'rm -rf "$profile"' EXIT
options='{"UseTaggedPDF":{"type":"boolean","value":"false"}}'  # smaller
convert() {
    filter=$1
    shift
    soffice "-env:UserInstallation=file://$profile" --headless \
        --convert-to "pdf:$filter:$options" --outdir . "$@"
}
convert writer_web_pdf_Export ./*.html
convert writer_pdf_Export ./*.fodt
