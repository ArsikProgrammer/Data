from __future__ import annotations

import json
import time
import xml.etree.ElementTree as ET
from typing import Callable, Iterator
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen
from urllib.robotparser import RobotFileParser

from .base import RawDoc


def fetch_bytes(url: str, user_agent: str, timeout: float = 30.0) -> tuple[bytes, str | None]:
    request = Request(url, headers={"User-Agent": user_agent})
    with urlopen(request, timeout=timeout) as response:
        return response.read(), response.headers.get_content_type()


def fetch_json(
    url: str,
    params: dict[str, object] | None = None,
    user_agent: str = "training-pipeline/0.1",
    timeout: float = 60.0,
) -> dict:
    if params:
        url = f"{url}?{urlencode(params)}"
    request = Request(
        url, headers={"User-Agent": user_agent, "Accept": "application/json"}
    )
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


class SitemapCollector:
    def __init__(
        self,
        sitemap_url: str,
        user_agent: str,
        allowed_hosts: set[str] | None = None,
        delay: float = 0.5,
        timeout: float = 30.0,
        max_urls: int | None = None,
        license_default: str | None = None,
        on_error: Callable[[str, str], None] | None = None,
    ):
        self.sitemap_url = sitemap_url
        self.user_agent = user_agent
        self.allowed_hosts = allowed_hosts
        self.delay = delay
        self.timeout = timeout
        self.max_urls = max_urls
        self.license_default = license_default
        self.on_error = on_error
        self.name = f"sitemap:{sitemap_url}"
        self._robots: dict[str, RobotFileParser] = {}

    def _robots_for(self, scheme: str, host: str) -> RobotFileParser:
        key = f"{scheme}://{host}"
        if key not in self._robots:
            parser = RobotFileParser()
            parser.set_url(key + "/robots.txt")
            try:
                parser.read()
            except Exception:
                parser = RobotFileParser()
                parser.parse([])
            self._robots[key] = parser
        return self._robots[key]

    def _sitemap_locs(self) -> list[str]:
        content, _ = fetch_bytes(self.sitemap_url, self.user_agent, self.timeout)
        root = ET.fromstring(content)
        locs: list[str] = []
        for element in root.iter():
            if element.tag.split("}")[-1] == "loc" and element.text:
                locs.append(element.text.strip())
        return locs

    def documents(self) -> Iterator[RawDoc]:
        try:
            locations = self._sitemap_locs()
        except Exception as error:
            if self.on_error:
                self.on_error(self.sitemap_url, f"sitemap: {error}")
            return
        if self.max_urls is not None:
            locations = locations[: self.max_urls]
        for url in locations:
            parsed = urlparse(url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                continue
            if self.allowed_hosts and parsed.hostname not in self.allowed_hosts:
                continue
            robots = self._robots_for(parsed.scheme, parsed.hostname)
            if not robots.can_fetch(self.user_agent, url):
                if self.on_error:
                    self.on_error(url, "disallowed by robots.txt")
                continue
            if self.delay:
                time.sleep(self.delay)
            try:
                content, content_type = fetch_bytes(url, self.user_agent, self.timeout)
            except Exception as error:
                if self.on_error:
                    self.on_error(url, f"fetch: {error}")
                continue
            yield RawDoc(
                content=content,
                url=url,
                content_type=content_type,
                license_default=self.license_default,
            )
