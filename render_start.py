"""Restore the private demo materials, then hand over to the adjacent launch.py."""

import os
import re
import runpy
import shutil
import sys
import tempfile
from html.parser import HTMLParser
from http.cookiejar import CookieJar
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit
from urllib.request import HTTPCookieProcessor, HTTPRedirectHandler, build_opener
from zipfile import BadZipFile, ZipFile


ROOT = Path(__file__).resolve().parent
MATERIALS = ROOT / "007_хакатон_ИИ"
REQUIRED = (
    "ЯМЗ_236_руководство по эксплуатации.pdf",
    "ЯМЗ_236_руководство по РЕМОНТУ.pdf",
    "yamz-536_re_2016.pdf",
    "yamz-536_rk_2013.pdf",
    "zmz-40904-40905_rk_2025.pdf",
    "zmz-5234_rk_2025.pdf",
    "neurodvs_hackathon_mock_2026-11-16.zip",
    "case_guidance.json",
)


def require_https(url):
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise ValueError("Требуется адрес HTTPS.")


class HTTPSRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        require_https(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


DRIVE_HOSTS = {"drive.google.com", "drive.usercontent.google.com", "docs.google.com"}
DRIVE_ACCESS_ERROR = (
    "Google Диск не выдал архив. Проверьте скачивание ZIP без входа в аккаунт "
    "и доступность файла по ссылке (включая лимит скачивания Google)."
)


def drive_download_url(url):
    parts = urlsplit(url)
    if parts.hostname not in DRIVE_HOSTS:
        return None
    query = parse_qs(parts.query)
    match = re.fullmatch(r"/file/(?:u/\d+/)?d/([\w-]+)(?:/[^/]*)?/?", parts.path)
    file_id = match[1] if match else query.get("id", [""])[0]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", file_id) or "/folders" in parts.path:
        raise SystemExit("В MATERIALS_ARCHIVE_URL нужна ссылка Google Диска на отдельный ZIP-файл.")
    params = {"id": file_id, "export": "download"}
    if query.get("resourcekey"):
        params["resourcekey"] = query["resourcekey"][0]
    return "https://drive.usercontent.google.com/download?" + urlencode(params)


class DriveDownloadForm(HTMLParser):
    """Read the large-file confirmation form sent to anonymous browsers."""

    def __init__(self):
        super().__init__()
        self.active = False
        self.action = None
        self.fields = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "form":
            self.active = attrs.get("id") == "download-form"
            if self.active:
                self.action = attrs.get("action")
        elif self.active and tag == "input" and attrs.get("type") == "hidden" and attrs.get("name"):
            self.fields[attrs["name"]] = attrs.get("value") or ""

    def handle_endtag(self, tag):
        if tag == "form":
            self.active = False

    def confirmed_url(self, response_url, original_url):
        parts = urlsplit(urljoin(response_url, self.action or ""))
        if (not self.action or parts.scheme != "https" or parts.hostname not in DRIVE_HOSTS
                or parts.path not in {"/download", "/uc"} or not self.fields.get("confirm")):
            raise SystemExit(DRIVE_ACCESS_ERROR)
        params = dict(parse_qs(urlsplit(original_url).query))
        params.update(parse_qs(parts.query))
        params.update(self.fields)
        return parts._replace(query=urlencode(params, doseq=True)).geturl()


def download(url, target):
    try:
        require_https(url)
        drive_url = drive_download_url(url)
        opener = build_opener(HTTPSRedirects(), HTTPCookieProcessor(CookieJar()))
        request_url = drive_url or url
        for attempt in range(2):
            with opener.open(request_url, timeout=60) as response:
                if response.headers.get_content_type() not in {"text/html", "application/xhtml+xml"}:
                    shutil.copyfileobj(response, target)
                    return
                if not drive_url:
                    raise SystemExit("По ссылке открылась веб-страница. Укажите HTTPS-ссылку для скачивания ZIP.")
                if attempt:
                    raise SystemExit(DRIVE_ACCESS_ERROR)
                form = DriveDownloadForm()
                form.feed(response.read(256 * 1024).decode("utf-8", errors="replace"))
                request_url = form.confirmed_url(response.geturl(), drive_url)
    except HTTPError as exc:
        raise SystemExit(f"Сервер архива вернул HTTP {exc.code}. Проверьте срок действия ссылки и доступ.") from None
    except Exception:
        # Network and URL parsing errors can contain the complete signed URL.
        raise SystemExit("Не удалось скачать архив. Проверьте HTTPS-ссылку в MATERIALS_ARCHIVE_URL и доступ к ней.") from None


def restore_materials(directory, url):
    missing = [name for name in REQUIRED if not (directory / name).is_file()]
    if not missing:
        return
    if not url:
        raise SystemExit(
            "В 007_хакатон_ИИ отсутствуют файлы: " + ", ".join(missing)
            + ". Добавьте их или задайте MATERIALS_ARCHIVE_URL."
        )

    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        stage = Path(temporary)
        with tempfile.TemporaryFile(dir=stage) as payload:
            download(url, payload)
            payload.seek(0)
            try:
                with ZipFile(payload) as archive:
                    entries = archive.namelist()
                    for name in missing:
                        if entries.count(name) != 1:
                            raise SystemExit(f"В корне ZIP нужен ровно один файл с именем {name}.")
                        with archive.open(name) as source, (stage / name).open("wb") as target:
                            shutil.copyfileobj(source, target)
                    if "qa_questions.json" in entries and not (directory / "qa_questions.json").is_file():
                        with archive.open("qa_questions.json") as source, (stage / "qa_questions.json").open("wb") as target:
                            shutil.copyfileobj(source, target)
            except (BadZipFile, RuntimeError, EOFError) as exc:
                raise SystemExit("Не удалось прочитать ZIP. Проверьте целостность архива и отсутствие пароля.") from exc

        for file in stage.iterdir():
            file.replace(directory / file.name)


def main():
    try:
        port = int(os.environ.get("PORT", "10000"))
        if not 1 <= port <= 65535:
            raise ValueError
    except ValueError:
        raise SystemExit("PORT должен быть целым числом от 1 до 65535.") from None

    restore_materials(MATERIALS, os.environ.pop("MATERIALS_ARCHIVE_URL", None))
    launcher = str(ROOT / "launch.py")
    os.environ["WEB_BIND_ADDRESS"] = "0.0.0.0"
    sys.argv = [launcher, f"--server.port={port}"]
    runpy.run_path(launcher, run_name="__main__")


if __name__ == "__main__":
    main()
