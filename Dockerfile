FROM python:3.12-slim

WORKDIR /app

# 1) Dependencies only: cached until pyproject.toml changes
COPY pyproject.toml README.md ./
RUN mkdir speed_coach && touch speed_coach/__init__.py \
    && pip install --no-cache-dir ".[dev]"

# 2) Real code: changing it no longer re-runs the install above
COPY speed_coach ./speed_coach
RUN pip install --no-cache-dir --no-deps -e .

COPY eval ./eval
COPY data ./data
COPY tests ./tests

ENV SPEED_COACH_HOME=/data
VOLUME /data

ENTRYPOINT ["python", "-m", "speed_coach.cli"]
CMD ["eval", "--provider", "offline", "--fail-under", "0.85"]