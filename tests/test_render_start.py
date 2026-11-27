from email.message import Message
from io import BytesIO
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit
from urllib.response import addinfourl
from zipfile import ZipFile

import pytest

import render_start


SHARE = "https://drive.google.com/file/d/demo_file/view?usp=sharing&resourcekey=demo-key"
DOWNLOAD = "https://drive.usercontent.google.com/download"


def response(body, mime, url=DOWNLOAD):
    headers = Message()
    headers["Content-Type"] = mime
    return addinfourl(BytesIO(body), headers, url)


def provide_responses(monkeypatch, *responses):
    opener = Mock()
    opener.open.side_effect = responses
    monkeypatch.setattr(render_start, "build_opener", lambda *handlers: opener)
    return opener


def test_drive_confirmation_then_restore(monkeypatch, tmp_path):
    form = b"""
        <form id="download-form" action="https://drive.usercontent.google.com/download">
          <input type="hidden" name="id" value="demo_file">
          <input type="hidden" name="confirm" value="t">
          <input type="hidden" name="uuid" value="one&amp;two">
        </form>"""
    zip_bytes = BytesIO()
    with ZipFile(zip_bytes, "w") as archive:
        for name in render_start.REQUIRED:
            archive.writestr(name, b"fixture")
    opener = provide_responses(monkeypatch, response(form, "text/html"),
                               response(zip_bytes.getvalue(), "application/zip"))
    render_start.restore_materials(tmp_path, SHARE)
    first, second = [urlsplit(call.args[0]) for call in opener.open.call_args_list]
    assert first.hostname == second.hostname == "drive.usercontent.google.com"
    assert parse_qs(first.query) == {"export": ["download"], "id": ["demo_file"],
                                    "resourcekey": ["demo-key"]}
    assert parse_qs(second.query) == {**parse_qs(first.query), "confirm": ["t"], "uuid": ["one&two"]}
    assert all((tmp_path / name).read_bytes() == b"fixture" for name in render_start.REQUIRED)


@pytest.mark.parametrize("url", [SHARE, DOWNLOAD + "?id=demo_file&confirm=t",
                                  "https://storage.example/archive.zip?signature=demo"])
def test_immediate_download(monkeypatch, url):
    provide_responses(monkeypatch, response(b"file", "application/octet-stream"))
    target = BytesIO()
    render_start.download(url, target)
    assert target.getvalue() == b"file"


def test_google_login_page(monkeypatch):
    opener = provide_responses(monkeypatch, response(b"<html>Sign in</html>", "text/html"))
    with pytest.raises(SystemExit, match="Google Диск не выдал архив"):
        render_start.download(SHARE, BytesIO())
    opener.open.assert_called_once()


def test_folder_link():
    with pytest.raises(SystemExit, match="отдельный ZIP-файл"):
        render_start.download("https://drive.google.com/drive/folders/demo", BytesIO())
