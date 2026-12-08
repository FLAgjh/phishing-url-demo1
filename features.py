"""Shared offline URL parsing and feature extraction."""

from collections import Counter
from dataclasses import dataclass
from ipaddress import ip_address
from math import log2
import re
from urllib.parse import urlsplit

import idna
import tldextract


EXTRACT = tldextract.TLDExtract(cache_dir=None, suffix_list_urls=())
FEATURE_VERSION = "root-path-v2"
SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
SCHEME_WITH_COLON = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*):")
BARE_HOST_PORT = re.compile(r"^[^:/?#]+:[0-9]+(?:[/?#]|$)")
BRACKETED_HOST = re.compile(r"^\[[^\[\]]+\](?::[0-9]+)?$")
BAD_PERCENT = re.compile(r"%(?![0-9a-fA-F]{2})")
PERCENT_ESCAPE = re.compile(r"%[0-9a-fA-F]{2}")

LENGTH = {
    "url_length": "网址长度", "host_length": "主机名长度", "path_length": "路径长度",
    "query_length": "查询串长度", "path_depth": "路径层级", "fragment_length": "片段长度",
}
CHARACTER = {
    "digit_count": "数字数量", "digit_ratio": "数字占比", "special_count": "非字母数字字符数",
    "hyphen_count": "连字符数量", "dot_count": "点号数量", "at_count": "@ 数量",
    "entropy": "字符香农熵", "unique_ratio": "不同字符占比", "ampersand_count": "& 数量",
}
STRUCTURE = {
    "subdomain_count": "子域名层级", "is_ip": "IP 地址主机", "punycode": "Punycode 标签",
    "encoded_count": "百分号编码数量", "is_https": "显式 HTTPS", "has_port": "显式端口",
    "has_userinfo": "含用户信息段", "suffix_length": "公共后缀长度",
}
FEATURE_LABELS = LENGTH | CHARACTER | STRUCTURE
FEATURE_NAMES = list(FEATURE_LABELS)
NEUTRAL_PREFIX = "neutral_"


class InvalidURL(ValueError):
    """Input could not be reliably interpreted as a web URL."""


@dataclass(frozen=True)
class URLFeatures:
    group: str
    canonical_key: tuple
    values: dict[str, int | float]
    observed_scheme: str
    neutral_lexical: dict[str, int | float] | None = None


def lexical_features(raw: str) -> dict[str, int | float]:
    counts = Counter(raw)
    length = len(raw)
    digits = sum(count for char, count in counts.items() if char.isdecimal())
    return {
        "url_length": length, "digit_count": digits, "digit_ratio": digits / length,
        "special_count": sum(count for char, count in counts.items() if not char.isalnum()),
        "hyphen_count": counts["-"], "dot_count": counts["."], "at_count": counts["@"],
        "entropy": -sum((count / length) * log2(count / length) for count in counts.values()),
        "unique_ratio": len(counts) / length, "ampersand_count": counts["&"],
        "encoded_count": len(PERCENT_ESCAPE.findall(raw)),
    }


# An HTTP prefix changes these quantities; the other lexical counts are invariant.
PREFIX_AFFECTED = ("url_length", "digit_ratio", "special_count", "entropy", "unique_ratio")


def extract_features(value: str, *, include_audit: bool = False) -> URLFeatures:
    raw = value.strip()
    if not raw:
        raise InvalidURL("请输入网址。")
    if len(raw) > 16384:
        raise InvalidURL("网址超过 16,384 个字符。")
    if "\\" in raw or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise InvalidURL("网址含空白、控制字符或反斜杠。")
    if BAD_PERCENT.search(raw):
        raise InvalidURL("网址含格式错误的百分号编码。")

    explicit_scheme = SCHEME.match(raw)
    authority_start = explicit_scheme.end() if explicit_scheme else 2 if raw.startswith("//") else 0
    ambiguous_scheme = SCHEME_WITH_COLON.match(raw)
    if not explicit_scheme and ambiguous_scheme:
        if "." not in ambiguous_scheme[1] or not BARE_HOST_PORT.match(raw):
            raise InvalidURL("请输入 HTTP 或 HTTPS 网址。")
    candidate = raw if explicit_scheme or raw.startswith("//") else f"//{raw}"
    try:
        parts = urlsplit(candidate)
        if explicit_scheme and parts.scheme not in {"http", "https"}:
            raise InvalidURL("请输入 HTTP 或 HTTPS 网址。")
        host = parts.hostname
        port = parts.port
    except InvalidURL:
        raise
    except ValueError as error:
        raise InvalidURL("主机或端口格式无效。") from error
    if not host or parts.netloc.endswith(":") or "%" in host:
        raise InvalidURL("主机或端口格式无效。")
    authority = parts.netloc.rsplit("@", 1)[-1]
    if ("[" in authority or "]" in authority) and not BRACKETED_HOST.fullmatch(authority):
        raise InvalidURL("IPv6 主机或端口格式无效。")

    # A single terminal dot is the DNS root marker.
    host = host.removesuffix(".")
    try:
        address = ip_address(host)
    except ValueError:
        address = None

    if address is None:
        try:
            normalized = idna.encode(host, uts46=True, std3_rules=True).decode("ascii").removesuffix(".")
        except idna.IDNAError as error:
            raise InvalidURL("域名格式无效。") from error
        labels = normalized.split(".")
        if len(labels) < 2 or labels[-1].isdigit() or "[" in authority:
            raise InvalidURL("请输入含域名或 IP 地址的有效网址。")
        domain = EXTRACT(normalized)
        registered = domain.top_domain_under_public_suffix
        if domain.suffix and not registered:
            raise InvalidURL("域名缺少公共后缀前的名称。")
        group = registered or ".".join(labels[-2:])
        subdomains = len(domain.subdomain.split(".")) if domain.subdomain else 0
        if not registered:
            subdomains = len(labels) - 2
        suffix_length = len(domain.suffix)
        punycode = any(label.startswith("xn--") for label in labels)
    else:
        normalized = address.compressed
        group = normalized
        subdomains = suffix_length = 0
        punycode = False

    scheme = parts.scheme or "http"
    default_port = 443 if scheme == "https" else 80
    path = parts.path or "/"
    key = (scheme, normalized, None if port == default_port else port, parts.username,
           parts.password, path, parts.query, parts.fragment)
    if not parts.path:
        # Insert the root slash before any query or fragment while preserving the other characters.
        path_start = authority_start + len(parts.netloc)
        raw = raw[:path_start] + "/" + raw[path_start:]
    lexical = lexical_features(raw)
    values = lexical | {
        "host_length": len(host), "path_length": len(path),
        "query_length": len(parts.query), "path_depth": sum(bool(segment) for segment in path.split("/")),
        "fragment_length": len(parts.fragment),
        "subdomain_count": subdomains, "is_ip": int(address is not None), "punycode": int(punycode),
        "is_https": int(parts.scheme == "https"), "has_port": int(port is not None), "has_userinfo": int(parts.username is not None),
        "suffix_length": suffix_length,
    }
    neutral = None
    if include_audit:
        without_prefix = lexical_features(raw[authority_start:]) if authority_start else lexical
        neutral = {name: without_prefix[name] for name in PREFIX_AFFECTED}
    return URLFeatures(group, key, values, parts.scheme or "unspecified", neutral)
