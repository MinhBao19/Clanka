import logging

from robotsim.configuration.schema import LoggingConfig


def configure_logging(config: LoggingConfig) -> None:

    logging.basicConfig(
        level=getattr(logging, config.level),
        format=config.format,
        force=True,
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
