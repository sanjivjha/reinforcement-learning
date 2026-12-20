# Reinforcement Learning: Trial, Error, Reward (companion code)

Companion code for *Reinforcement Learning: Trial, Error, Reward* by Sanjiv Kumar Jha, a Step by Step book (2026). Every number and figure in the book is printed by a script here.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python code/get_data.py      # downloads 2024 and Jan-Sep 2025 DE-LU day-ahead prices from SMARD (not shipped)
python code/ch01.py          # one script per chapter
```

The notebooks in `notebooks/` mirror the scripts. CPU is enough unless a notebook says otherwise.

Prices: Bundesnetzagentur | SMARD.de (day-ahead, Germany-Luxembourg, hourly). `code/get_data.py` downloads them; they are not redistributed here because SMARD's licence for wholesale prices is still under review. Torch's CPU build: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## License

The code is released under the MIT License (see `LICENSE`). The SMARD price data is not included and keeps its own terms.
