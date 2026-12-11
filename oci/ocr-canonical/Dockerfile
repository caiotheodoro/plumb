FROM ubuntu@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd

ENV PLUMB_CANONICAL_OCR=1 \
    PLUMB_REQUIRE_CANONICAL_OCR=1 \
    PLUMB_OCI_IMAGE_DIGEST=sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd \
    UV_PYTHON=/opt/python/bin/python3.12 \
    UV_NO_EDITABLE=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ca-certificates \
      tesseract-ocr=5.5.0-1build1 \
      libtesseract5=5.5.0-1build1 \
      tesseract-ocr-eng=1:4.1.0-2build1 \
    && rm -rf /var/lib/apt/lists/*

COPY runtime/python /opt/python
COPY runtime/uv /usr/local/bin/uv
COPY repo /opt/plumb
WORKDIR /opt/plumb/eval
RUN /usr/local/bin/uv sync --no-editable --extra dev

CMD ["/usr/local/bin/uv", "run", "--extra", "dev", "python", "-m", "pytest", "-q", "tests/test_ocr_parse.py"]
