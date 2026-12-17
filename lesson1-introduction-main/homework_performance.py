import torch
import time


SIZES = [
    (64, 1024, 1024),
    (128, 512, 512),
    (256, 256, 256)
]

OPERATIONS = {
    "Матричное умножение": lambda a, b: torch.matmul(a, b),
    "Сложение": lambda a, b: torch.add(a, b),
    "Умножение": lambda a, b: torch.mul(a, b),
    "Транспонирование": lambda a, b: a.transpose(-2, -1).contiguous(),
    "Сумма элементов": lambda a, b: torch.sum(a)
}


def measure_cpu(operation, A, B):
    """Измеряет время выполнения операции на CPU (в миллисекундах)."""
    start = time.perf_counter()
    result = operation(A, B)
    end = time.perf_counter()
    elapsed = (end - start) * 1000
    del result
    return elapsed


def measure_gpu(operation, A, B):
    """Измеряет время выполнения операции на GPU с помощью CUDA-событий."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    # Прогрев: выполняем операцию один раз, чтобы инициализировать ядра
    _ = operation(A, B)
    torch.cuda.synchronize()

    start.record()
    result = operation(A, B)
    end.record()
    torch.cuda.synchronize()

    elapsed = start.elapsed_time(end)
    del result
    return elapsed


def benchmark():
    """Сравнивает производительность CPU и GPU для набора операций."""
    print("СРАВНЕНИЕ ПРОИЗВОДИТЕЛЬНОСТИ CPU И CUDA")
    print("Версия PyTorch:", torch.__version__)

    cuda_available = torch.cuda.is_available()
    if cuda_available:
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("CUDA недоступна. Проверка будет выполнена только на CPU.")

    print("\n")

    # Для анализа соберём данные
    results = []

    for size in SIZES:
        print("=" * 75)
        print("Размер тензоров:", size)
        print("=" * 75)

        A = torch.rand(size)
        B = torch.rand(size)

        print(
            f"{'Операция':<25} | "
            f"{'CPU (мс)':<15} | "
            f"{'GPU (мс)':<15} | "
            f"{'Ускорение':<12}"
        )
        print("-" * 75)

        A_gpu = B_gpu = None
        if cuda_available:
            A_gpu = A.to("cuda")
            B_gpu = B.to("cuda")

        for name, operation in OPERATIONS.items():
            cpu_time = measure_cpu(operation, A, B)

            if cuda_available:
                gpu_time = measure_gpu(operation, A_gpu, B_gpu)
                if gpu_time > 0:
                    speedup = cpu_time / gpu_time
                    speedup_text = f"{speedup:.2f}x"
                else:
                    speedup_text = "N/A"
                gpu_text = f"{gpu_time:.2f}"
                results.append((size, name, cpu_time, gpu_time, speedup))
            else:
                gpu_text = "N/A"
                speedup_text = "N/A"
                results.append((size, name, cpu_time, None, None))

            print(
                f"{name:<25} | "
                f"{cpu_time:<15.2f} | "
                f"{gpu_text:<15} | "
                f"{speedup_text:<12}"
            )

        del A, B, A_gpu, B_gpu
        if cuda_available:
            torch.cuda.empty_cache()
        print()

    # Анализ результатов (пункт 3.4)
    print("\n" + "=" * 75)
    print("АНАЛИЗ РЕЗУЛЬТАТОВ")
    print("=" * 75)

    if not cuda_available:
        print("CUDA недоступна, поэтому сравнение невозможно. "
              "Запустите на машине с GPU для получения ускорения.")
        return

    # Найдём операцию с наибольшим средним ускорением
    from collections import defaultdict
    speedups = defaultdict(list)
    for _, name, _, _, sp in results:
        if sp is not None:
            speedups[name].append(sp)

    avg_speedup = {name: sum(v)/len(v) for name, v in speedups.items()}
    best_op = max(avg_speedup, key=avg_speedup.get)
    print(f"1. Наибольшее среднее ускорение на GPU: «{best_op}» "
          f"({avg_speedup[best_op]:.2f}x).")

    print("2. Почему некоторые операции могут быть медленнее на GPU?")
    print("   - Накладные расходы на передачу данных CPU↔GPU.")
    print("   - Для маленьких тензоров GPU может не успеть загрузиться.")
    print("   - Некоторые операции (например, сумма) требуют редукции, "
          "что не всегда эффективно на GPU при малых размерах.")

    print("3. Влияние размера матриц:")
    print("   - С ростом размера ускорение на GPU обычно увеличивается, "
          "так как GPU лучше утилизирует параллелизм.")
    print("   - Для очень больших тензоров может возникнуть нехватка памяти.")

    print("4. Передача данных между CPU и GPU:")
    print("   - Каждая передача .to('cuda') или .cpu() добавляет задержку.")
    print("   - В бенчмарке мы не включаем время передачи в замер, "
          "но в реальных задачах его нужно учитывать.")
    print("   - Если операция выполняется один раз, передача может "
          "нивелировать выигрыш от GPU.")


def main():
    benchmark()


if __name__ == "__main__":
    main()