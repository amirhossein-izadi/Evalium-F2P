FROM evalium-dev:py39-pytest835
COPY mpmath-1.2.1-py3-none-any.whl /tmp/
RUN echo "604bc21bd22d2322a177c73bdb573994ef76e62edd595d17e00aff24b0667e5c  /tmp/mpmath-1.2.1-py3-none-any.whl" | sha256sum -c - && python -m pip install --no-index /tmp/mpmath-1.2.1-py3-none-any.whl
