"""Restore the private demo materials, then hand over to the adjacent launch.py."""

import os
import runpy
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener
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


def download(url, target):
    try:
        require_https(url)
        with build_opener(HTTPSRedirects()).open(url, timeout=60) as response:
            shutil.copyfileobj(response, target)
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
