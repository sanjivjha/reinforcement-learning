# Trial, Error, Reward: companion code

Companion code for *Trial, Error, Reward* by Sanjiv Kumar Jha (Step by Step series, 2026). Every number and figure in the book is printed by a script here.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python code/get_data.py      # if the book uses downloaded data; data is not shipped
python code/ch01.py          # one script per chapter
```

The notebooks in `notebooks/` mirror the scripts. CPU is enough unless a notebook says otherwise.

Data files are downloaded from their original publishers by `code/get_data.py` and are not redistributed here; see each source's own terms.
