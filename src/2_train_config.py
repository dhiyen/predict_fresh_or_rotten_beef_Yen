from dataclasses import dataclass
from pathlib import Path

@dataclass
class TrainConfig:
    data_root: Path
    output_root: Path
    model_name: str
    image_size: int
    batch_size: int
    epochs: int
    learning_rate: float
    weight_decay: float
    val_ratio: float
    seed: int
    num_workers: int
    keep_last_runs: int = 5
    generate_markdown_report: bool = True