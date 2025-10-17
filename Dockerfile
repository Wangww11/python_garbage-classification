FROM ubuntu:latest
LABEL authors="www"

ENTRYPOINT ["top", "-b"]