"""Error types with deterministic exit codes."""

EXIT_OK = 0
EXIT_ERROR = 1          # generic failure
EXIT_USAGE = 2          # bad arguments / invalid config
EXIT_DEPENDENCY = 3     # missing dependency or external tool
EXIT_PREFLIGHT = 4      # hardware / disk preflight failed
EXIT_VERIFY = 5         # verification gate failed


class KryptosError(Exception):
    exit_code = EXIT_ERROR

    def __init__(self, message: str, hint: str | None = None, exit_code: int | None = None):
        super().__init__(message)
        self.message = message
        self.hint = hint
        if exit_code is not None:
            self.exit_code = exit_code


class ConfigError(KryptosError):
    exit_code = EXIT_USAGE


class DependencyError(KryptosError):
    exit_code = EXIT_DEPENDENCY


class PreflightError(KryptosError):
    exit_code = EXIT_PREFLIGHT


class VerifyError(KryptosError):
    exit_code = EXIT_VERIFY
