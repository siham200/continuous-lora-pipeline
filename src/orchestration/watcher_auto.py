
import time
import threading
from pathlib import Path

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from src.orchestration.pipeline import (
    ROOT,
    RAW_DIR,
    run_pipeline,
    STABILITY_CHECKS,
    STABILITY_DELAY_SECONDS
)


processing = set()
processing_lock = threading.Lock()


def wait_until_file_is_ready(file_path):
    """Attend que la copie du fichier soit terminée."""

    previous_size = -1
    stable_count = 0

    for _ in range(60):
        if not file_path.exists():
            return False

        current_size = file_path.stat().st_size

        if current_size > 0 and current_size == previous_size:
            stable_count += 1
        else:
            stable_count = 0

        if stable_count >= STABILITY_CHECKS:
            return True

        previous_size = current_size
        time.sleep(STABILITY_DELAY_SECONDS)

    return False


def process_file(file_path):
    file_path = Path(file_path).resolve()

    if file_path.suffix.lower() != ".jsonl":
        return

    with processing_lock:
        if file_path in processing:
            return
        processing.add(file_path)

    try:
        print(f"\nNouveau fichier détecté : {file_path.name}")

        if not wait_until_file_is_ready(file_path):
            print("Fichier incomplet ou copie trop longue.")
            return

        run_pipeline(file_path)

    except Exception as error:
        print(f"Erreur de traitement : {error}")

    finally:
        with processing_lock:
            processing.discard(file_path)


class NewDataHandler(FileSystemEventHandler):

    def on_created(self, event):
        if not event.is_directory:
            process_file(event.src_path)

    def on_moved(self, event):
        if not event.is_directory:
            process_file(event.dest_path)


def main():

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    observer = Observer()
    observer.schedule(
        NewDataHandler(),
        str(RAW_DIR),
        recursive=False
    )

    observer.start()

    print("\n========================================")
    print("CONTINUOUS LORA WATCHER ACTIVE")
    print("Dossier surveillé :", RAW_DIR)
    print("Dépose un nouveau fichier JSONL.")
    print("CTRL + C pour arrêter.")
    print("========================================\n")

    try:
        while True:
            time.sleep(1)

    except KeyboardInterrupt:
        print("\nArrêt du watcher...")

    finally:
        observer.stop()
        observer.join()


if __name__ == "__main__":
    main()
