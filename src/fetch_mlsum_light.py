"""Téléchargement sélectif (colonnaire) de MLSUM (`fr`) avec requêtes HTTP Range résilientes.

Utilise `requests.Session` avec timeouts stricts (`connect=15s`, `read=30s`) et
reprises automatiques par plage d'octets (`HTTP 206`), afin d'éviter les blocages
infinis d'`aiohttp` et de ne transférer que les colonnes utiles (`title`, `summary`,
`topic`, `date`, `url`) sans télécharger la colonne `text` (~900 Mo).
"""

from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import requests

BASE_URL = "https://huggingface.co/datasets/reciTAL/mlsum/resolve/refs%2Fconvert%2Fparquet/fr"
SHARDS = {
    "validation": ["validation/0000.parquet"],
    "test": ["test/0000.parquet"],
    "train": ["train/0000.parquet", "train/0001.parquet", "train/0002.parquet"],
}
LIGHT_COLUMNS = ["title", "summary", "topic", "date", "url"]


class ResilientHttpRangeFile(io.RawIOBase):
    """Fichier virtuel seekable basé sur `requests` + `HTTP Range` avec reprise."""

    def __init__(self, url: str, timeout: tuple[int, int] = (15, 30), max_retries: int = 8) -> None:
        self.url = url
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()
        self.pos = 0
        self._resolved_url = url
        self.size = self._fetch_size()

    def _fetch_size(self) -> int:
        for attempt in range(1, self.max_retries + 1):
            try:
                with self.session.head(
                    self.url,
                    allow_redirects=True,
                    timeout=self.timeout,
                ) as resp:
                    resp.raise_for_status()
                    self._resolved_url = resp.url
                    length = resp.headers.get("Content-Length")
                    if length is not None:
                        return int(length)
                # Secours via Content-Range sur 1 octet
                with self.session.get(
                    self._resolved_url,
                    headers={"Range": "bytes=0-0"},
                    timeout=self.timeout,
                ) as r2:
                    r2.raise_for_status()
                    cr = r2.headers.get("Content-Range", "")
                    if r2.status_code == 206 and "/" in cr:
                        return int(cr.split("/")[-1])
            except Exception as exc:
                print(f"  [HTTP] HEAD tentative {attempt}/{self.max_retries}: {exc}", flush=True)
                time.sleep(min(2 * attempt, 10))
        raise RuntimeError(f"Impossible d'obtenir la taille de {self.url}")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"whence invalide: {whence}")
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if size is None or size < 0:
            end = self.size - 1
        else:
            if size == 0:
                return b""
            end = min(self.pos + size - 1, self.size - 1)

        headers = {"Range": f"bytes={self.pos}-{end}"}
        for attempt in range(1, self.max_retries + 1):
            try:
                with self.session.get(
                    self._resolved_url,
                    headers=headers,
                    timeout=self.timeout,
                    allow_redirects=True,
                ) as resp:
                    if resp.status_code != 206:
                        raise RuntimeError(
                            f"Le serveur n'a pas honoré Range (HTTP {resp.status_code})"
                        )
                    match = re.fullmatch(
                        r"bytes (\d+)-(\d+)/(\d+|\*)",
                        resp.headers.get("Content-Range", ""),
                    )
                    if not match or int(match.group(1)) != self.pos:
                        raise RuntimeError("En-tête Content-Range absent ou incohérent")
                    data = resp.content
                    expected = int(match.group(2)) - int(match.group(1)) + 1
                    if len(data) != expected or expected > end - self.pos + 1:
                        raise RuntimeError("Taille de la réponse HTTP Range incohérente")
                    self.pos += len(data)
                    return data
            except Exception as exc:
                print(
                    f"  [HTTP] Range {self.pos}-{end} tentative {attempt}/{self.max_retries}: {exc}",
                    flush=True,
                )
                time.sleep(min(2 * attempt, 12))
                # Rafraîchir l'URL signée si elle a expiré
                self._resolved_url = self.url
        raise RuntimeError(f"Échec Range {self.pos}-{end} sur {self.url}")

    def readinto(self, b: bytearray | memoryview) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def close(self) -> None:
        self.session.close()
        super().close()


def get_project_root() -> Path:
    """Retourne le répertoire racine du projet."""
    return Path(__file__).resolve().parent.parent


def extract_parquet_footer_stats(meta: pq.FileMetaData) -> dict[str, Any]:
    """Extrait les statistiques du pied de page Parquet (lignes et nulls par colonne)."""
    col_stats: dict[str, dict[str, int]] = {}
    for rg_idx in range(meta.num_row_groups):
        rg = meta.row_group(rg_idx)
        for col_idx in range(rg.num_columns):
            col_meta = rg.column(col_idx)
            name = col_meta.path_in_schema
            entry = col_stats.setdefault(
                name,
                {"num_values": 0, "null_count": 0, "compressed_bytes": 0, "uncompressed_bytes": 0},
            )
            entry["compressed_bytes"] += int(col_meta.total_compressed_size)
            entry["uncompressed_bytes"] += int(col_meta.total_uncompressed_size)
            entry["num_values"] += int(col_meta.num_values)
            if col_meta.statistics is not None and col_meta.statistics.has_null_count:
                entry["null_count"] += int(col_meta.statistics.null_count)
    return {
        "num_rows": int(meta.num_rows),
        "num_row_groups": int(meta.num_row_groups),
        "columns": col_stats,
    }


def fetch_shard_columns(
    url: str,
    out_path: Path,
    columns: list[str] = LIGHT_COLUMNS,
) -> dict[str, Any]:
    """Télécharge uniquement les colonnes demandées d'un shard Parquet distant."""
    footer_meta_path = out_path.with_suffix(".meta.json")
    if out_path.exists() and footer_meta_path.exists():
        print(f"[Cache] Shard déjà présent : {out_path.name}", flush=True)
        return json.loads(footer_meta_path.read_text(encoding="utf-8"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rg_dir = out_path.parent / f"_{out_path.stem}_rg"
    rg_dir.mkdir(parents=True, exist_ok=True)

    print(f"  [{out_path.name}] lecture du pied de page Parquet...", flush=True)
    with ResilientHttpRangeFile(url) as remote_file:
        buf_file = io.BufferedReader(remote_file, buffer_size=65536)
        pf = pq.ParquetFile(buf_file)
        footer_stats = extract_parquet_footer_stats(pf.metadata)
        n_groups = pf.metadata.num_row_groups
        print(
            f"  [{out_path.name}] {footer_stats['num_rows']} lignes, {n_groups} groupes.",
            flush=True,
        )

        t0 = time.perf_counter()
        writer = None
        try:
            for rg_idx in range(n_groups):
                rg_cache = rg_dir / f"rg_{rg_idx:04d}.parquet"
                if rg_cache.exists():
                    tbl = pq.read_table(rg_cache)
                else:
                    tbl = pf.read_row_group(rg_idx, columns=columns)
                    pq.write_table(tbl, rg_cache, compression="snappy")
                if writer is None:
                    writer = pq.ParquetWriter(
                        out_path,
                        tbl.schema,
                        compression="snappy",
                    )
                writer.write_table(tbl)
                elapsed = time.perf_counter() - t0
                print(
                    f"  [{out_path.name}] groupe {rg_idx + 1}/{n_groups} ({elapsed:.1f}s)",
                    flush=True,
                )
        finally:
            if writer is not None:
                writer.close()

        if writer is None:
            raise ValueError(f"Aucun groupe de lignes dans le shard {url}")
    footer_meta_path.write_text(
        json.dumps(footer_stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return footer_stats


def fetch_all_light(splits: tuple[str, ...] = ("validation", "test", "train")) -> dict[str, Any]:
    """Télécharge les colonnes légères des splits demandés dans `data/raw/mlsum_fr_light/`."""
    out_dir = get_project_root() / "data" / "raw" / "mlsum_fr_light"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_stats: dict[str, Any] = {}

    for split_name in splits:
        split_stats: list[dict[str, Any]] = []
        for rel_path in SHARDS[split_name]:
            shard_name = rel_path.replace("/", "_")
            url = f"{BASE_URL}/{rel_path}"
            print(f"=== Téléchargement sélectif : {rel_path} ===", flush=True)
            stats = fetch_shard_columns(url, out_dir / shard_name)
            split_stats.append(stats)
        all_stats[split_name] = split_stats

    (out_dir / "parquet_footer_stats.json").write_text(
        json.dumps(all_stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Terminé : fichiers légers sauvegardés dans {out_dir}", flush=True)
    return all_stats


if __name__ == "__main__":
    fetch_all_light()
