"""drive_sync.py
Unified Google Drive <-> Local artifact synchronization for BOTH Google Colab
and local macOS/Linux workspaces (UCU AI 2026 HW4).

Ensures every intermediate and final artifact (JSONL inference caches, validation
summaries, per-skill accuracy tables, error reports, plots, LoRA checkpoints, and
Kaggle submissions) lives in one canonical Google Drive folder
(`MyDrive/<gdrive_folder>/<subdir>`) and syncs automatically to/from fast local disk
(`/content/hw4_work/<subdir>` on Colab or `runs/<subdir>` locally).

Supported backends (auto-detected in order):
  1. `colab`: /content/drive/MyDrive/<gdrive_folder>/<subdir> <-> /content/hw4_work/<subdir>
  2. `gdrive_desktop`: ~/Library/CloudStorage/GoogleDrive-*/My Drive/<gdrive_folder>/<subdir> <-> runs/<subdir>
  3. `rclone`: <rclone_remote>:<gdrive_folder>/<subdir> <-> runs/<subdir>
  4. `gdrive_api`: Google Drive v3 API via OAuth (`gdrive_client_secrets.json`) <-> runs/<subdir>
  5. `local_only`: runs/<subdir> (prints setup hint if no remote backend is configured)
"""

import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Union


def _find_local_gdrive_desktop_root() -> Optional[Path]:
    """Detects Google Drive for Desktop mount on macOS/Linux/Windows."""
    candidates = [
        Path.home() / "Google Drive" / "My Drive",
        Path.home() / "GoogleDrive" / "My Drive",
        Path("/Volumes/GoogleDrive/My Drive"),
    ]
    cloud_storage = Path.home() / "Library" / "CloudStorage"
    if cloud_storage.exists():
        for entry in sorted(cloud_storage.iterdir()):
            if entry.is_dir() and entry.name.startswith("GoogleDrive"):
                my_drive = entry / "My Drive"
                if my_drive.exists():
                    candidates.insert(0, my_drive)
    for c in candidates:
        if c.exists() and c.is_dir():
            return c
    return None


def _detect_rclone_gdrive_remote(preferred: Optional[str] = None) -> Optional[str]:
    """Checks if `rclone` is installed and has a configured Google Drive remote."""
    if shutil.which("rclone") is None:
        return None
    try:
        res = subprocess.run(
            ["rclone", "listremotes", "--long"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode != 0:
            return None
        drive_remotes = []
        for line in res.stdout.splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1].lower() == "drive":
                rname = parts[0].rstrip(":")
                drive_remotes.append(rname)
        if preferred and preferred in drive_remotes:
            return preferred
        return drive_remotes[0] if drive_remotes else None
    except Exception:
        return None


class _DriveAPIClient:
    """Lightweight Google Drive v3 API wrapper (used only if gdrive_client_secrets.json exists)."""

    SCOPES = ["https://www.googleapis.com/auth/drive.file"]

    def __init__(self, folder_parts: List[str], client_secrets_path: Path, token_path: Path):
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build

        creds = None
        if token_path.exists():
            creds = Credentials.from_authorized_user_file(str(token_path), self.SCOPES)
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(str(client_secrets_path), self.SCOPES)
                creds = flow.run_local_server(port=0)
            token_path.parent.mkdir(parents=True, exist_ok=True)
            token_path.write_text(creds.to_json(), encoding="utf-8")

        self.service = build("drive", "v3", credentials=creds)
        parent_id: Optional[str] = None
        for part in folder_parts:
            parent_id = self._get_or_create_folder(part, parent_id=parent_id)
        self.folder_id = parent_id

    def _get_or_create_folder(self, name: str, parent_id: Optional[str] = None) -> str:
        q = f"name='{name}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
        if parent_id:
            q += f" and '{parent_id}' in parents"
        resp = self.service.files().list(q=q, spaces="drive", fields="files(id, name)").execute()
        files = resp.get("files", [])
        if files:
            return files[0]["id"]
        meta: Dict[str, object] = {"name": name, "mimeType": "application/vnd.google-apps.folder"}
        if parent_id:
            meta["parents"] = [parent_id]
        created = self.service.files().create(body=meta, fields="id").execute()
        return created["id"]

    def list_files(self) -> Dict[str, str]:
        q = f"'{self.folder_id}' in parents and trashed=false"
        resp = self.service.files().list(q=q, spaces="drive", fields="files(id, name)", pageSize=500).execute()
        return {f["name"]: f["id"] for f in resp.get("files", [])}

    def download(self, remote_name: str, local_path: Path) -> bool:
        from googleapiclient.http import MediaIoBaseDownload

        files = self.list_files()
        if remote_name not in files:
            return False
        local_path.parent.mkdir(parents=True, exist_ok=True)
        request = self.service.files().get_media(fileId=files[remote_name])
        with open(local_path, "wb") as fh:
            downloader = MediaIoBaseDownload(fh, request)
            done = False
            while not done:
                _, done = downloader.next_chunk()
        return True

    def upload(self, local_path: Path, remote_name: str) -> None:
        from googleapiclient.http import MediaFileUpload

        files = self.list_files()
        media = MediaFileUpload(str(local_path), resumable=True)
        if remote_name in files:
            self.service.files().update(fileId=files[remote_name], media_body=media).execute()
        else:
            meta = {"name": remote_name, "parents": [self.folder_id]}
            self.service.files().create(body=meta, media_body=media, fields="id").execute()


class ArtifactStore:
    """Unified Google Drive <-> Local artifact store for Colab & Local HW4 workflows.

    Usage:
        # On Colab: fast local scratch in /content/hw4_work/01_inference_prompting,
        # automatically synced to MyDrive/ai_hw4_checkpoints/01_inference_prompting.
        store = ArtifactStore(subdir="01_inference_prompting")
        store.pull_all()                          # Resume any prior runs from Drive
        cache_p = store.path("val_gemma_cot.jsonl")
        ...
        store.push("val_gemma_cot.jsonl")         # Immediately sync after each run
        store.push_all()                          # Upload all results on completion

        # Locally (macOS): pull everything Colab uploaded into runs/01_inference_prompting/
        store = ArtifactStore(subdir="01_inference_prompting")
        store.pull_all()
    """

    def __init__(
        self,
        subdir: str = "01_inference_prompting",
        gdrive_folder: str = "ai_hw4_checkpoints",
        local_dir: Optional[Union[str, Path]] = None,
        rclone_remote: Optional[str] = None,
        client_secrets_path: Union[str, Path] = "gdrive_client_secrets.json",
        token_path: Union[str, Path] = Path.home() / ".config" / "ai_hw4" / "gdrive_token.json",
    ):
        self.gdrive_folder = gdrive_folder
        self.subdir = subdir.strip("/")
        self.in_colab = Path("/content").exists()

        if local_dir is not None:
            self.local_dir = Path(local_dir)
        elif self.in_colab:
            self.local_dir = Path("/content/hw4_work") / self.subdir
        else:
            self.local_dir = Path("runs") / self.subdir
        self.local_dir.mkdir(parents=True, exist_ok=True)

        self.backend = "local_only"
        self.remote_dir: Optional[Path] = None
        self.rclone_remote: Optional[str] = None
        self.api_client: Optional[_DriveAPIClient] = None

        # 1. Colab Google Drive mount
        if self.in_colab:
            drive_root = Path("/content/drive/MyDrive")
            if not drive_root.exists():
                try:
                    from google.colab import drive  # type: ignore[import-not-found]

                    drive.mount("/content/drive")
                except Exception as e:
                    print(f"[ArtifactStore]: Warning — Colab Drive mount failed ({e}).")
            if drive_root.exists():
                self.remote_dir = drive_root / gdrive_folder / self.subdir
                self.remote_dir.mkdir(parents=True, exist_ok=True)
                self.backend = "colab"

        # 2. Local macOS/Linux Google Drive for Desktop mount
        if self.backend == "local_only":
            desktop_root = _find_local_gdrive_desktop_root()
            if desktop_root is not None:
                self.remote_dir = desktop_root / gdrive_folder / self.subdir
                self.remote_dir.mkdir(parents=True, exist_ok=True)
                self.backend = "gdrive_desktop"

        # 3. Local rclone Google Drive remote
        if self.backend == "local_only":
            rc = _detect_rclone_gdrive_remote(preferred=rclone_remote)
            if rc is not None:
                self.rclone_remote = f"{rc}:{gdrive_folder}/{self.subdir}"
                subprocess.run(["rclone", "mkdir", self.rclone_remote], check=False, capture_output=True)
                self.backend = "rclone"

        # 4. Native Python Google Drive API via OAuth client secrets
        if self.backend == "local_only" and Path(client_secrets_path).exists():
            try:
                folder_parts = [p for p in [gdrive_folder, *self.subdir.split("/")] if p]
                self.api_client = _DriveAPIClient(folder_parts, Path(client_secrets_path), Path(token_path))
                self.backend = "gdrive_api"
            except Exception as e:
                print(f"[ArtifactStore]: Warning — Drive API init failed ({e}). Falling back to local_only.")

        self._print_status()

    def _print_status(self) -> None:
        if self.backend in ("colab", "gdrive_desktop"):
            print(
                f"[ArtifactStore]: Backend='{self.backend}' | "
                f"Drive='{self.remote_dir}' <-> Local='{self.local_dir.resolve()}'"
            )
        elif self.backend == "rclone":
            print(
                f"[ArtifactStore]: Backend='rclone' | "
                f"Remote='{self.rclone_remote}' <-> Local='{self.local_dir.resolve()}'"
            )
        elif self.backend == "gdrive_api":
            print(
                f"[ArtifactStore]: Backend='gdrive_api' | "
                f"Drive='{self.gdrive_folder}/{self.subdir}' <-> Local='{self.local_dir.resolve()}'"
            )
        else:
            print(
                f"[ArtifactStore]: Backend='local_only' | Local='{self.local_dir.resolve()}'\n"
                f"  -> To enable automatic local <-> Google Drive sync on macOS, either:\n"
                f"     (A) Install Google Drive for Desktop:  brew install --cask google-drive\n"
                f"     (B) Install & configure rclone (30s):  brew install rclone && rclone config  (create a 'drive' remote)"
            )

    def path(self, filename: str) -> Path:
        """Returns the fast local working path for `filename`."""
        p = self.local_dir / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def remote_exists(self, filename: str) -> bool:
        if self.backend in ("colab", "gdrive_desktop") and self.remote_dir is not None:
            return (self.remote_dir / filename).exists()
        if self.backend == "rclone" and self.rclone_remote is not None:
            res = subprocess.run(
                ["rclone", "lsf", f"{self.rclone_remote}/{filename}"],
                capture_output=True,
                text=True,
                check=False,
            )
            return res.returncode == 0 and bool(res.stdout.strip())
        if self.backend == "gdrive_api" and self.api_client is not None:
            return filename in self.api_client.list_files()
        return False

    def exists(self, filename: str) -> bool:
        """True if `filename` exists either locally or on Google Drive."""
        return self.path(filename).exists() or self.remote_exists(filename)

    def pull(self, filename: str, force: bool = False) -> Path:
        """Copies `filename` from Google Drive -> fast local working dir if newer/missing."""
        lp = self.path(filename)
        if self.backend == "local_only":
            return lp

        if self.backend in ("colab", "gdrive_desktop") and self.remote_dir is not None:
            rp = self.remote_dir / filename
            if rp.exists() and rp.is_file():
                need_copy = force or (not lp.exists()) or (rp.stat().st_mtime > lp.stat().st_mtime + 1.0)
                if need_copy:
                    lp.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(rp, lp)
                    print(f"  [Drive -> Local]: {filename} ({lp.stat().st_size / 1e6:.2f} MB)")
        elif self.backend == "rclone" and self.rclone_remote is not None:
            if force or not lp.exists():
                res = subprocess.run(
                    ["rclone", "copyto", f"{self.rclone_remote}/{filename}", str(lp)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if res.returncode == 0 and lp.exists():
                    print(f"  [rclone Drive -> Local]: {filename} ({lp.stat().st_size / 1e6:.2f} MB)")
        elif self.backend == "gdrive_api" and self.api_client is not None:
            if force or not lp.exists():
                if self.api_client.download(filename, lp):
                    print(f"  [Drive API -> Local]: {filename} ({lp.stat().st_size / 1e6:.2f} MB)")

        return lp

    def push(self, filename: str) -> None:
        """Copies `filename` from local working dir -> Google Drive."""
        lp = self.path(filename)
        if not lp.exists():
            raise FileNotFoundError(f"Cannot push missing local artifact: {lp}")
        if self.backend == "local_only":
            return

        if self.backend in ("colab", "gdrive_desktop") and self.remote_dir is not None:
            rp = self.remote_dir / filename
            rp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(lp, rp)
            print(f"  [Local -> Drive]: {filename} ({lp.stat().st_size / 1e6:.2f} MB)")
        elif self.backend == "rclone" and self.rclone_remote is not None:
            subprocess.run(
                ["rclone", "copyto", str(lp), f"{self.rclone_remote}/{filename}"],
                check=True,
            )
            print(f"  [Local -> rclone Drive]: {filename} ({lp.stat().st_size / 1e6:.2f} MB)")
        elif self.backend == "gdrive_api" and self.api_client is not None:
            self.api_client.upload(lp, filename)
            print(f"  [Local -> Drive API]: {filename} ({lp.stat().st_size / 1e6:.2f} MB)")

    def pull_all(self, force: bool = False) -> List[Path]:
        """Pulls all existing files from Google Drive -> local working dir (recursively)."""
        pulled: List[Path] = []
        if self.backend in ("colab", "gdrive_desktop") and self.remote_dir is not None:
            for rp in sorted(self.remote_dir.rglob("*")):
                if rp.is_file():
                    rel = rp.relative_to(self.remote_dir).as_posix()
                    pulled.append(self.pull(rel, force=force))
        elif self.backend == "rclone" and self.rclone_remote is not None:
            subprocess.run(["rclone", "copy", self.rclone_remote, str(self.local_dir)], check=False)
            pulled = [p for p in sorted(self.local_dir.rglob("*")) if p.is_file()]
            print(f"[ArtifactStore]: Pulled {len(pulled)} files from {self.rclone_remote} -> {self.local_dir}")
        elif self.backend == "gdrive_api" and self.api_client is not None:
            for name in self.api_client.list_files():
                pulled.append(self.pull(name, force=force))
        return pulled

    def push_all(self) -> List[str]:
        """Uploads all files currently in `local_dir` -> Google Drive (recursively)."""
        pushed: List[str] = []
        if self.backend == "local_only":
            print(f"[ArtifactStore]: local_only mode — all files saved locally at {self.local_dir.resolve()}")
            return pushed

        if self.backend == "rclone" and self.rclone_remote is not None:
            subprocess.run(["rclone", "copy", str(self.local_dir), self.rclone_remote], check=True)
            pushed = [
                p.relative_to(self.local_dir).as_posix()
                for p in sorted(self.local_dir.rglob("*"))
                if p.is_file()
            ]
            print(f"[ArtifactStore]: Pushed {len(pushed)} files -> {self.rclone_remote}")
            return pushed

        for lp in sorted(self.local_dir.rglob("*")):
            if lp.is_file():
                rel = lp.relative_to(self.local_dir).as_posix()
                self.push(rel)
                pushed.append(rel)
        print(f"[ArtifactStore]: Pushed {len(pushed)} files to Google Drive ({self.backend}).")
        return pushed

    # Alias matching ai-hw-3 naming
    sync_all_from_drive = pull_all


def pack_and_push_src(
    subdir: str,
    src_dir: Union[str, Path] = "src",
    gdrive_folder: str = "ai_hw4_checkpoints",
    zip_name: str = "src.zip",
) -> Path:
    """Packages `src/` (excluding __pycache__/*.pyc) into `src.zip` and uploads it
    to `MyDrive/<gdrive_folder>/<subdir>/src.zip` so each notebook run has its own
    isolated code snapshot on Google Drive.
    """
    src_path = Path(src_dir).resolve()
    if not src_path.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src_path}")

    store = ArtifactStore(subdir=subdir, gdrive_folder=gdrive_folder)
    zip_path = store.path(zip_name)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_p in sorted(src_path.rglob("*")):
            if file_p.is_file() and "__pycache__" not in file_p.parts and file_p.suffix != ".pyc":
                arcname = Path(src_path.name) / file_p.relative_to(src_path)
                zf.write(file_p, arcname.as_posix())

    store.push(zip_name)
    print(
        f"[SrcBundle]: Packed {src_path.name}/ -> {zip_path} "
        f"({zip_path.stat().st_size / 1e3:.1f} KB) and synced to '{gdrive_folder}/{subdir}/{zip_name}'."
    )
    return zip_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="HW4 Google Drive artifact & src.zip sync utility.")
    parser.add_argument("--subdir", required=True, help="Notebook folder inside ai_hw4_checkpoints (e.g. 01_inference_prompting)")
    parser.add_argument("--gdrive-folder", default="ai_hw4_checkpoints")
    parser.add_argument("--push-src", action="store_true", help="Pack src/ into src.zip and upload to Drive/<subdir>/")
    parser.add_argument("--pull-all", action="store_true", help="Pull all artifacts from Drive/<subdir>/ into runs/<subdir>/")
    args = parser.parse_args()

    if args.push_src:
        pack_and_push_src(subdir=args.subdir, gdrive_folder=args.gdrive_folder)
    if args.pull_all:
        ArtifactStore(subdir=args.subdir, gdrive_folder=args.gdrive_folder).pull_all()

