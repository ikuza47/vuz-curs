"""Модуль поэтапной генерации случайных чисел с выгрузкой в чанки и объединением."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class BatchGenerationMeta:
    """Метаданные батчевой генерации и объединения файлов."""

    generator_name: str
    total_count: int
    chunk_size: int
    num_chunks: int
    chunk_files: list[str]
    merged_file: str
    gen_time_sec: float
    io_time_sec: float


def generate_in_chunks(
    generator_name: str,
    generator_fn: Callable[[int], np.ndarray],
    total_count: int,
    chunks_dir: str,
    merged_file: str,
    chunk_size: int = 50_000,
) -> tuple[np.ndarray, BatchGenerationMeta]:
    """Генерирует total_count значений uint32 партиями по chunk_size, сохраняя в файлы.

    После завершения генерации последовательно объединяет все файлы чанков
    в единый бинарный файл merged_file и возвращает итоговый массив numpy.
    """
    os.makedirs(chunks_dir, exist_ok=True)
    os.makedirs(os.path.dirname(merged_file), exist_ok=True)

    # Очищаем старые чанки этого запуска, чтобы не смешать прогоны
    for existing in os.listdir(chunks_dir):
        if existing.endswith(".bin"):
            os.remove(os.path.join(chunks_dir, existing))

    chunk_files: list[str] = []
    remaining = total_count
    chunk_idx = 0
    gen_elapsed = 0.0
    io_elapsed = 0.0

    while remaining > 0:
        current_n = min(chunk_size, remaining)
        chunk_idx += 1

        t0 = time.perf_counter()
        arr = np.asarray(generator_fn(current_n), dtype=np.uint32)
        t1 = time.perf_counter()
        gen_elapsed += t1 - t0

        if arr.size != current_n:
            raise ValueError(
                f"Ожидалось {current_n} значений, получено {arr.size} от {generator_name}"
            )

        chunk_path = os.path.join(chunks_dir, f"chunk_{chunk_idx:04d}.bin")
        t2 = time.perf_counter()
        arr.tofile(chunk_path)
        t3 = time.perf_counter()
        io_elapsed += t3 - t2

        chunk_files.append(chunk_path)
        remaining -= current_n

    t_merge0 = time.perf_counter()
    merged_path = merge_chunks(chunk_files, merged_file, expected_count=total_count)
    t_merge1 = time.perf_counter()
    io_elapsed += t_merge1 - t_merge0

    data = np.fromfile(merged_path, dtype=np.uint32)
    meta = BatchGenerationMeta(
        generator_name=generator_name,
        total_count=total_count,
        chunk_size=chunk_size,
        num_chunks=len(chunk_files),
        chunk_files=chunk_files,
        merged_file=merged_path,
        gen_time_sec=gen_elapsed,
        io_time_sec=io_elapsed,
    )
    return data, meta


def merge_chunks(
    chunk_files: list[str],
    merged_file: str,
    expected_count: int | None = None,
) -> str:
    """Объединяет список бинарных файлов-чанков uint32 в единый файл."""
    os.makedirs(os.path.dirname(merged_file), exist_ok=True)
    total_elements = 0

    with open(merged_file, "wb") as out_f:
        for path in sorted(chunk_files):
            part = np.fromfile(path, dtype=np.uint32)
            total_elements += int(part.size)
            out_f.write(part.tobytes())

    if expected_count is not None and total_elements != expected_count:
        raise RuntimeError(
            f"Ошибка объединения: ожидалось {expected_count} элементов, записано {total_elements}"
        )
    return merged_file
