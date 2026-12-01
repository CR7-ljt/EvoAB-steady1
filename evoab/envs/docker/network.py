"""Shared Docker build network resolution for CLI, Studio and SDK image pulls."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import os
from urllib.parse import urlsplit, urlunsplit
import urllib.request

#: Host variables forwarded into image builds (package and model mirrors).
BUILD_VARIABLES: tuple[str, ...] = (
    "PIP_INDEX_URL",
    "UV_INDEX_URL",
    "UV_DEFAULT_INDEX",
    "HF_ENDPOINT",
    "UBUNTU_MIRROR",
)
#: Host proxy variables forwarded into image builds when the proxy is active or explicitly enabled.
PROXY_VARIABLES: tuple[str, ...] = (
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
)
#: Default mirrors used when neither a working host proxy nor direct Hugging Face access is available.
CHINA_MIRRORS: dict[str, str] = {
    "UBUNTU_MIRROR": "mirrors.tuna.tsinghua.edu.cn",
    "PIP_INDEX_URL": "https://pypi.tuna.tsinghua.edu.cn/simple",
    "UV_DEFAULT_INDEX": "https://pypi.tuna.tsinghua.edu.cn/simple",
    "HF_ENDPOINT": "https://hf-mirror.com",
}

_PROBE_URL = "https://huggingface.co/api/health"
_PROBE_TIMEOUT_S = 3.0


@dataclass(frozen=True)
class BuildNetwork:
    """Resolved network settings passed to ``docker build``."""

    mode: str
    label: str
    proxy_vars: dict[str, str]
    build_vars: dict[str, str]

    def docker_build_args(self) -> list[str]:
        arguments = ["--network", "host"]
        for key, value in self.proxy_vars.items():
            arguments += ["--build-arg", f"{key}={value}"]
        for key, value in self.build_vars.items():
            arguments += ["--build-arg", f"{key}={value}"]
        return arguments


def _proxy_map(proxy_vars: Mapping[str, str]) -> dict[str, str]:
    proxies: dict[str, str] = {}
    for scheme in ("http", "https"):
        value = proxy_vars.get(f"{scheme}_proxy") or proxy_vars.get(f"{scheme.upper()}_PROXY")
        if value:
            proxies[scheme] = value
    return proxies


def _redact_proxy(url: str) -> str:
    parsed = urlsplit(url)
    if not parsed.scheme or not parsed.netloc:
        return url
    host = parsed.netloc.rsplit("@", 1)[-1]
    return urlunsplit((parsed.scheme, host, parsed.path, "", ""))


def _probe_hub(proxies: dict[str, str]) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler(proxies))
    request = urllib.request.Request(_PROBE_URL, method="HEAD")
    try:
        with opener.open(request, timeout=_PROBE_TIMEOUT_S):
            return True
    except Exception:
        return False


def _proxy_override(environ: Mapping[str, str]) -> bool | None:
    raw = (environ.get("EVOAB_CONTAINER_BUILD_PROXY") or "").strip()
    if not raw:
        return None
    if raw == "1":
        return True
    if raw == "0":
        return False
    raise ValueError("EVOAB_CONTAINER_BUILD_PROXY must be '0' or '1'")


def resolve_build_network(
    environ: Mapping[str, str] | None = None,
    *,
    probe: Callable[[dict[str, str]], bool] = _probe_hub,
) -> BuildNetwork:
    """Resolve proxy and mirror build arguments once for CLI, Studio and SDK.

    Precedence:
    1. Explicit ``BUILD_VARIABLES`` in ``environ`` are always kept.
    2. ``EVOAB_CONTAINER_BUILD_PROXY=1`` forwards host proxy variables; ``=0`` disables them.
    3. Otherwise, when an HTTP(S) host proxy is set and reaches Hugging Face, forward it;
       stale or unreachable proxies are ignored.
    4. Without a forwarded proxy and without an explicit mirror override, probe direct access
       to Hugging Face and fall back to mainland China mirrors when unreachable.
    """
    env = os.environ if environ is None else environ
    explicit_build = {key: env[key] for key in BUILD_VARIABLES if env.get(key)}
    host_proxy = {key: env[key] for key in PROXY_VARIABLES if env.get(key)}
    proxies = _proxy_map(host_proxy)
    override = _proxy_override(env)

    use_proxy = False
    if override is True:
        use_proxy = bool(host_proxy)
    elif override is None and proxies:
        use_proxy = probe(proxies)

    if use_proxy:
        display = _redact_proxy(proxies.get("https") or proxies.get("http") or next(iter(host_proxy.values())))
        return BuildNetwork(
            mode="proxy",
            label=f"host proxy ({display})",
            proxy_vars=host_proxy,
            build_vars=explicit_build,
        )

    if any(key in explicit_build for key in CHINA_MIRRORS):
        return BuildNetwork(
            mode="custom",
            label="configured package and model mirrors",
            proxy_vars={},
            build_vars=explicit_build,
        )

    if probe({}):
        return BuildNetwork(
            mode="direct",
            label="public package and model hubs",
            proxy_vars={},
            build_vars=explicit_build,
        )

    return BuildNetwork(
        mode="mirrors",
        label="mainland China mirrors (Tsinghua, hf-mirror)",
        proxy_vars={},
        build_vars={**CHINA_MIRRORS, **explicit_build},
    )
